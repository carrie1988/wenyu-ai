"""编程 Agent：装配工具、沙箱与审批，执行一轮任务并给出报告。"""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    InterruptOnConfig,
    ModelFallbackMiddleware,
    TodoListMiddleware,
)
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from agentweft.adapters.chat_model import kernel_model
from agentweft.adapters.conversation import KernelTools, converse
from agentweft.adapters.langgraph import FlowContext, checkpoints
from agentweft.contracts import (
    AgentWeftError,
    Application,
    Budget,
    ErrorCode,
    Mode,
    Phase,
    Run,
)
from examples.coding.confinement import Confine, system_confinement
from examples.coding.contracts import (
    CODER,
    FALLBACK,
    Approvals,
    Report,
    Settings,
    Task,
    UndoReport,
    UndoRequest,
)
from examples.coding.editing import EDIT_FILES, FileEditing
from examples.coding.prompts import instructions
from examples.coding.sandbox import WorkspaceSandbox
from examples.coding.supervision import Activity, Once
from examples.coding.tools import (
    ASK_USER,
    RUN_ON_HOST,
    host_command_tool,
    mcp_tools,
    question_tool,
)
from examples.coding.verification import executed, verify
from examples.coding.workspace import Journal, Workspace, subdirectory

# Deep Agents 的配置名称。
_HARNESS = "agentweft-coding"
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

register_harness_profile(
    _HARNESS,
    HarnessProfile(
        # 由 edit_files 代替，它能一次修改多个文件，并在审批时展示差异。
        excluded_tools=frozenset({"write_file", "edit_file", "delete"}),
        # 子 Agent 不会继承审批设置，因此关闭。
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    ),
)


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
        journal = Journal(workspace, run_id)
        async with workspace.locked():
            workspace.discard_expired()
            await sandbox.prepare()
            async with journal.recorded(), mcp_tools(settings.mcp, sandbox) as remote:
                agent = await _build(run, task, settings, sandbox, workspace, remote)
                state = await converse(
                    run, agent, task.text, continues=task.continues, max_steps=_MAX_STEPS
                )
            changed = await journal.changes()
        messages = _this_turn(state["messages"])
        return Report(
            reply=messages[-1].text,
            changed=changed,
            commands=[item for item in executed(messages) if item],
            verification=verify(messages, changed=bool(changed)),
        )


async def _build(
    run: Run,
    task: Task,
    settings: Settings,
    sandbox: WorkspaceSandbox,
    workspace: Workspace,
    remote: Mapping[str, Any],
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """装配 Agent。

    Args:
        run: 运行接口。
        task: 任务。
        settings: 实例参数。
        sandbox: 执行环境。
        workspace: 工作区。
        remote: MCP 工具。

    Returns:
        可以执行的 Agent。
    """
    records = workspace.run_directory(_run_id(run))
    skills = [workspace.path / name for name in settings.skills]
    editing = FileEditing(sandbox, records / "reviews")
    trusted = {
        f"{name}_{tool}" for name, server in settings.mcp.items() for tool in server.trusted_tools
    }
    model, fallback = (
        kernel_model(run, role, _HARNESS, narrated=True, context_tokens=settings.context_tokens)
        for role in (CODER, FALLBACK)
    )
    return create_deep_agent(
        model=model,
        tools=[
            host_command_tool(sandbox.cwd, settings.command_timeout_s),
            question_tool(),
            *remote.values(),
        ],
        system_prompt=await instructions(sandbox),
        skills=[str(path) for path in skills if path.is_dir()] or None,
        backend=CompositeBackend(
            default=sandbox, routes={}, artifacts_root=str(_output(workspace, _run_id(run)))
        ),
        # 靠前的在外层：先算差异，再审批，再登记执行，最后计入预算并通知用户。
        middleware=[
            editing,
            HumanInTheLoopMiddleware(
                approval_rules(task.approvals, editing, remote.keys() - trusted),
                interrupt_mode="per_call",
            ),
            Once(records / "started"),
            KernelTools(run),
            Activity(run, editing.describe),
            ModelFallbackMiddleware(fallback, fallback_on=_can_switch_model),
            TodoListMiddleware(),
        ],
        context_schema=FlowContext,
        checkpointer=checkpoints(run),
    )


def approval_rules(
    mode: Approvals, editing: FileEditing, remote: Collection[str]
) -> dict[str, bool | InterruptOnConfig]:
    """列出需要用户处理的工具，以及用户可以怎样处理。

    Args:
        mode: 审批方式。
        editing: 修改文件的工具，用来生成差异。
        remote: 需要审批的 MCP 工具。

    Returns:
        工具名与审批设置。拒绝时的说明会告诉模型。
    """
    command = InterruptOnConfig(allowed_decisions=["approve", "edit", "reject"])
    rules: dict[str, bool | InterruptOnConfig] = dict.fromkeys(remote, command)
    rules[RUN_ON_HOST] = command
    rules[ASK_USER] = InterruptOnConfig(allowed_decisions=["respond"])
    if mode is not Approvals.AUTO:
        rules["execute"] = command
    if mode is Approvals.ASK:
        rules[EDIT_FILES] = InterruptOnConfig(
            allowed_decisions=["approve", "reject"], description=editing.describe
        )
    return rules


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


def _output(workspace: Workspace, run_id: UUID) -> Path:
    """保存命令完整输出与历史摘要的目录，在沙箱内可以读写。

    Args:
        workspace: 工作区。
        run_id: 任务编号。

    Returns:
        目录。
    """
    return workspace.boundary.private / "output" / str(run_id)


def _this_turn(messages: Sequence[AnyMessage]) -> Sequence[AnyMessage]:
    """取出本轮的消息。

    Args:
        messages: 全部消息。

    Returns:
        从用户最后一次要求开始的消息。
    """
    start = max(index for index, item in enumerate(messages) if isinstance(item, HumanMessage))
    return messages[start:]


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
