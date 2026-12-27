"""编程 Agent：用 dcode 执行一轮任务并给出报告，加上沙箱、审批规则、快照与完成证据。"""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from deepagents_code.approval_mode import ApprovalMode
from deepagents_code.auto_mode import mcp_tool_is_coherently_read_only
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    InterruptOnConfig,
    ModelFallbackMiddleware,
    TodoListMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from agentweft.adapters.chat_model import kernel_model
from agentweft.adapters.conversation import this_turn
from agentweft.adapters.dcode import answer_schema, converse_with_dcode, dcode_agent
from agentweft.adapters.dcode_hosting import Workplace
from agentweft.adapters.resuming import Interrupts
from agentweft.contracts import (
    AgentWeftError,
    Application,
    Budget,
    ErrorCode,
    Mode,
    ModelRole,
    Phase,
    Run,
)
from examples.coding.confinement import Confine, system_confinement
from examples.coding.contracts import (
    CODER,
    FALLBACK,
    Approvals,
    Grade,
    Report,
    Settings,
    Task,
    UndoReport,
    UndoRequest,
)
from examples.coding.editing import EDIT_FILES, FileEditing
from examples.coding.prompts import Project, instructions
from examples.coding.sandbox import WorkspaceSandbox
from examples.coding.supervision import Activity, Ledger
from examples.coding.tools import (
    RUN_ON_HOST,
    McpTools,
    host_command_tool,
    mcp_tools,
    web_tools,
)
from examples.coding.verification import EDITING, commands, verify
from examples.coding.workspace import (
    Journal,
    Workspace,
    assistant_id,
    refuse_links_outside,
    subdirectory,
)

# 单次执行最多经过的步数。中间件也计入步数，因此远大于模型调用次数；实际用量由预算限制。
_MAX_STEPS = 2_000
# 改用备用模型的条件：主模型还没有输出内容就失败。
_MODEL_FAILURES = frozenset(
    {
        ErrorCode.UPSTREAM_REJECTED,
        ErrorCode.UPSTREAM_THROTTLED,
        ErrorCode.UPSTREAM_UNAVAILABLE,
        ErrorCode.UPSTREAM_TIMEOUT,
    }
)
# 每种审批方式下自动批准的 dcode 工具。`REVIEW` 由 dcode 的分类器决定。
_AUTOMATIC: dict[Approvals, frozenset[str]] = {
    Approvals.ASK: frozenset(),
    Approvals.EDITS: EDITING | {"task"},
    Approvals.AUTO: EDITING | {"task", "execute"},
    Approvals.REVIEW: frozenset(),
}


class CodingAgent:
    """编程 Agent 的业务逻辑。

    Attributes:
        confine: 系统沙箱；None 表示本机没有可用的沙箱，此时拒绝执行。
    """

    def __init__(self, confine: Confine | None = None) -> None:
        """选择沙箱。

        Args:
            confine: 系统沙箱；None 表示自动选择。
        """
        self.confine = confine or system_confinement()

    async def code(self, run: Run, task: Task) -> Report:
        """执行一轮任务。等待审批或崩溃之后，会从头进入本方法，并从检查点继续。

        Args:
            run: 运行接口。
            task: 任务。

        Returns:
            报告。

        Raises:
            AgentWeftError: 没有可用的沙箱，或任务执行失败。
        """
        if self.confine is None:
            raise AgentWeftError(
                ErrorCode.UNSUPPORTED,
                "本机没有可用的沙箱。macOS 需要 sandbox-exec，Linux 需要安装 bubblewrap",
                phase=Phase.ADMISSION,
            )
        settings, run_id = run.settings(Settings), _run_id(run)
        workspace = Workspace.locate(settings, run.principal.subject_id, task.workspace)
        cwd = subdirectory(workspace.path, task.directory)
        sandbox = WorkspaceSandbox(
            workspace.boundary, cwd, self.confine, settings.command_timeout_s
        )
        journal, ledger = (
            Journal(workspace, run_id),
            Ledger(workspace.run_directory(run_id) / "calls"),
        )
        async with workspace.locked():
            workspace.discard_expired()
            await sandbox.prepare()
            async with journal.recorded():
                reply, grade = await _Turn(run, task, settings, workspace, sandbox, ledger).play()
            changed = await journal.changes()
        return Report(
            reply=reply,
            changed=changed,
            commands=commands(ledger.records()),
            verification=verify(ledger.records(), workspace.path, changed=bool(changed)),
            grade=grade,
        )


@dataclass(frozen=True, slots=True)
class _Turn:
    """用 dcode 对话一轮。

    Attributes:
        run: 运行接口。
        task: 任务。
        settings: 实例参数。
        workspace: 工作区。
        sandbox: 执行环境。
        ledger: 有副作用的调用的记录。
    """

    run: Run
    task: Task
    settings: Settings
    workspace: Workspace
    sandbox: WorkspaceSandbox
    ledger: Ledger

    async def play(self) -> tuple[str, Grade | None]:
        """装配 Agent 并对话。

        Returns:
            答复与评审结论。
        """
        # dcode 直接在本进程中读写这几处，不经过沙箱。
        refuse_links_outside(self.workspace.boundary.memory, "AGENTS.md", "agents")
        refuse_links_outside(self.workspace.path, ".deepagents/agents")
        run_id = _run_id(self.run)
        output = self.workspace.boundary.private / "output" / str(run_id)
        file = self.workspace.run_directory(run_id) / "mcp.json"
        async with (
            mcp_tools(self.settings.mcp, self.sandbox, file) as remote,
            dcode_agent(
                self.run,
                self._model(CODER),
                assistant_id(self.run.principal.subject_id),
                workplace=Workplace(self.sandbox, output),
                middleware=self._middleware(),
                **self._building(remote),
            ) as (agent, _),
        ):
            reviewed = self.task.approvals is Approvals.REVIEW
            state = await converse_with_dcode(
                self.run,
                agent,
                self.task.text,
                mode=ApprovalMode.AUTO if reviewed else ApprovalMode.MANUAL,
                interrupts=Interrupts(approve(self._automatic()), answer_schema),
                state={"rubric": self.task.rubric},
                continues=self.task.continues,
                max_steps=_MAX_STEPS,
            )
            thread: RunnableConfig = {"configurable": {"thread_id": str(run_id)}}
            saved = (await agent.aget_state(thread)).values if self.task.rubric else {}
        return this_turn(self.run, state)[-1].text, _grade(saved)

    def _model(self, role: ModelRole) -> BaseChatModel:
        """连接一个模型。

        Args:
            role: 模型角色。

        Returns:
            经由框架调用的模型。
        """
        return kernel_model(
            self.run, role, narrated=True, context_tokens=self.settings.context_tokens
        )

    def _building(self, remote: McpTools) -> dict[str, Any]:
        """得出传给 dcode 的参数，它的各项功能都开启。

        Args:
            remote: MCP 工具。

        Returns:
            `create_cli_agent` 的参数。
        """
        cwd, web = self.sandbox.cwd, web_tools()
        reading = [*web, *filter(mcp_tool_is_coherently_read_only, remote.tools)]
        return {
            "cwd": cwd,
            "project_context": Project(cwd, self.workspace.path),
            "system_prompt": instructions(cwd, search=len(web) > 1),
            "tools": [
                host_command_tool(cwd, self.settings.command_timeout_s),
                *web,
                *remote.tools,
            ],
            "mcp_tools": remote.tools,
            "mcp_server_info": remote.servers,
            "goal_criteria_tools": reading,
            "rubric_grader_tools": reading,
            "enable_interpreter": True,
            "auto_mode_enabled": self.task.approvals is Approvals.REVIEW,
            **self.settings.dcode,
        }

    def _middleware(self) -> list[AgentMiddleware[Any, Any, Any]]:
        """得出加在主 Agent 与每个子 Agent 上的中间件。

        Returns:
            中间件，靠前的在外层：先算差异，再审批，再登记执行，最后通知用户。
        """
        records = self.workspace.run_directory(_run_id(self.run))
        editing = FileEditing(self.sandbox, records / "reviews")
        rules = {RUN_ON_HOST: InterruptOnConfig(allowed_decisions=["approve", "edit", "reject"])}
        if self.task.approvals is Approvals.ASK:
            rules[EDIT_FILES] = InterruptOnConfig(
                allowed_decisions=["approve", "reject"], description=editing.describe
            )
        return [
            editing,
            _ReviewEachCall({**rules}, interrupt_mode="per_call"),
            self.ledger,
            Activity(self.run, {EDIT_FILES: editing.describe}),
            ModelFallbackMiddleware(self._model(FALLBACK), fallback_on=_can_switch_model),
            TodoListMiddleware(),
        ]

    def _automatic(self) -> frozenset[str]:
        """列出自动批准的工具。

        Returns:
            工具名，包括运维列为可信的 MCP 工具。
        """
        trusted = {
            f"{name}_{tool}"
            for name, server in self.settings.mcp.items()
            for tool in server.trusted_tools
        }
        return _AUTOMATIC[self.task.approvals] | trusted


class _ReviewEachCall(HumanInTheLoopMiddleware[Any, Any, Any]):
    """逐次审批本示例自己的工具。名称与 dcode 的审批中间件不同，两者才能同时使用。"""

    # 中间件名称。
    name = "ReviewEachCall"


def _grade(state: Mapping[str, Any]) -> Grade | None:
    """取得最近一次评审的结论。dcode 只把它保存在检查点中，不随最终状态返回。

    Args:
        state: 检查点中的完整状态。

    Returns:
        结论；没有评审时为 None。
    """
    evaluations = state.get("_rubric_evaluations")
    if not evaluations:
        return None
    last = evaluations[-1]
    gaps = [f"{item['name']}：{item['gap']}" for item in last["criteria"] if not item["passed"]]
    return Grade(result=last["result"], explanation=last["explanation"], gaps=gaps)


def approve(names: Collection[str]) -> Callable[[Any], Any]:
    """按工具名自动批准 dcode 的审批请求。

    Args:
        names: 可以自动批准的工具名。

    Returns:
        由请求得出回答的函数。同时提出的操作必须一起回答，有一项不能自动批准就全部交给用户。
    """

    def decide(request: Any) -> Any:
        """回答一次请求。

        Args:
            request: 中断的内容。

        Returns:
            全部批准；需要用户处理时为 None。
        """
        actions = request.get("action_requests") if isinstance(request, Mapping) else None
        if not actions or any(item["name"] not in names for item in actions):
            return None
        return {"decisions": [{"type": "approve"} for _ in actions]}

    return decide


def _can_switch_model(error: Exception) -> bool:
    """判断主模型失败后能否改用备用模型。

    Args:
        error: 主模型的错误。

    Returns:
        还没有输出任何内容时可以；否则用户会看到两份不同的回复。
    """
    return (
        isinstance(error, AgentWeftError)
        and error.code in _MODEL_FAILURES
        and error.phase is not Phase.RESULT
    )


def _run_id(run: Run) -> UUID:
    """取得任务编号。

    Args:
        run: 运行接口。

    Returns:
        任务编号。

    Raises:
        RuntimeError: 不是长任务。
    """
    if run.run_id is None:
        raise RuntimeError("编程 Agent 只能作为长任务执行")
    return run.run_id


async def undo(run: Run, request: UndoRequest) -> UndoReport:
    """撤销一轮任务对文件的修改。文件之后又被修改过时拒绝。

    Args:
        run: 运行接口。
        request: 要撤销的任务。

    Returns:
        已恢复的文件。
    """
    settings = run.settings(Settings)
    workspace = Workspace.locate(settings, run.principal.subject_id, request.workspace)
    async with workspace.locked():
        return UndoReport(restored=await Journal(workspace, request.run_id).undo())


def coding_application(confine: Confine | None = None) -> Application[Task, Report]:
    """创建编程应用的声明。

    Args:
        confine: 系统沙箱；None 表示自动选择。

    Returns:
        应用声明。
    """
    return Application(
        name="coding.agent",
        permission="coding.use",
        input=Task,
        output=Report,
        handler=CodingAgent(confine).code,
        mode=Mode.DURABLE,
        budget=Budget(wall_s=3_600, tool_calls=400, model_tokens=5_000_000),
        models=(CODER, FALLBACK),
        settings=Settings,
    )


# 撤销修改。
UNDO = Application(
    name="coding.undo",
    permission="coding.use",
    input=UndoRequest,
    output=UndoReport,
    handler=undo,
    mode=Mode.DURABLE,
    budget=Budget(wall_s=600, tool_calls=0),
    settings=Settings,
)
