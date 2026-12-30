"""用 Deep Agents 执行自主节点。模型调用、工具授权、预算与并发仍由内核控制。

Deep Agents 自带的能力默认全部开启：委派子 Agent、保存在内存中的文件工具，以及自动压缩历史。
没有传入 `backend` 时，文件工具不接触磁盘，也不能执行命令。
"""

import json
from dataclasses import dataclass, field
from typing import Any

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel

from agentweft.adapters.chat_model import kernel_model
from agentweft.adapters.langgraph import scope_of
from agentweft.contracts import (
    Action,
    ActionTicket,
    AgentWeftError,
    ErrorCode,
    ModelRole,
    Phase,
    Run,
    Tool,
)
from agentweft.kernel.errors import MisuseError
from agentweft.kernel.scope import RunScope

# 只允许使用声明过的工具的配置名称。
_PROFILE = "agentweft-declared-tools"
# Deep Agents 默认附带的文件、命令、待办与委派工具，只允许声明的工具时关闭。
_DEFAULT_TOOLS = frozenset(
    {
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "delete",
        "glob",
        "grep",
        "execute",
        "task",
        "write_todos",
        "compact_conversation",
    }
)
# 可以告诉模型、由它换一种做法的错误。其余错误直接结束本次执行。
_RECOVERABLE = frozenset(
    {
        ErrorCode.INVALID_INPUT,
        ErrorCode.NOT_FOUND,
        ErrorCode.UNSUPPORTED,
        ErrorCode.UPSTREAM_REJECTED,
        ErrorCode.UPSTREAM_TIMEOUT,
        ErrorCode.UPSTREAM_INVALID,
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentSpec[Out: BaseModel]:
    """一个自主节点的声明。

    Attributes:
        role: 模型角色。
        instructions: 系统指令。
        tools: 可以调用的只读工具，必须声明了 `model_view`。
        actions: 可以提交的写动作，Agent 只能得到提案凭证。
        output: 最终结果的模型。
        max_steps: 模型与工具交替的最多步数。
        only_declared: 是否只允许使用声明的工具，此时关闭 Deep Agents 自带的工具与子 Agent。
    """

    role: ModelRole
    instructions: str
    output: type[Out]
    tools: tuple[Tool[Any, Any], ...] = ()
    actions: tuple[Action[Any, Any], ...] = ()
    max_steps: int = 40
    only_declared: bool = False


@dataclass(frozen=True, slots=True)
class AgentResult[Out: BaseModel]:
    """自主节点的结果。

    Attributes:
        output: 结构化结果。
        tickets: 期间提交的写入意图，流程据此等待执行结果。
    """

    output: Out
    tickets: list[ActionTicket] = field(default_factory=list)


async def run_agent[Out: BaseModel](
    run: Run, spec: AgentSpec[Out], request: str, **building: Any
) -> AgentResult[Out]:
    """执行一个自主节点。中途崩溃时整个节点重跑，不保存中间对话。

    Args:
        run: 运行接口。
        spec: 节点声明。
        request: 交给 Agent 的任务。
        building: 传给 `create_deep_agent` 的其他参数，例如 `subagents`、`skills`、`backend` 与
            `middleware`。

    Returns:
        结构化结果与提案凭证。

    Raises:
        AgentWeftError: 被拒绝、预算用尽、步数超限或模型失败。
        MisuseError: 声明有问题：名称重复，缺少说明，工具没有 `model_view`，或只允许声明的工具时
            传入了 Skill。
    """
    scope = scope_of(run)
    tickets: list[ActionTicket] = []
    tools: list[BaseTool] = [_read_tool(scope, tool) for tool in spec.tools]
    tools += [_write_tool(scope, action, tickets) for action in spec.actions]
    tools += building.pop("tools", ())
    declared = frozenset(tool.name for tool in tools) | {spec.output.__name__}
    if len(declared) != len(tools) + 1:
        raise MisuseError("工具、写动作或输出模型的名称重复")
    restricted: dict[str, Any] = {}
    if spec.only_declared:
        if building.get("skills"):
            raise MisuseError("Skill 的正文由 read_file 读取，不能与 only_declared=True 同时使用")
        restricted = {"harness": _PROFILE, "allowed": declared}
    options: dict[str, Any] = {"checkpointer": False} | building
    agent: Any = create_deep_agent(
        model=kernel_model(run, spec.role, **restricted),
        tools=tools,
        system_prompt=spec.instructions,
        response_format=ToolStrategy(spec.output),
        **options,
    )
    try:
        state = await agent.ainvoke(
            {"messages": [{"role": "user", "content": request}]},
            {"recursion_limit": spec.max_steps},
        )
    except GraphRecursionError:
        raise AgentWeftError(
            ErrorCode.BUDGET_EXHAUSTED, "Agent 步数超过上限", phase=Phase.RESULT
        ) from None
    output = state.get("structured_response")
    if not isinstance(output, spec.output):
        raise AgentWeftError(
            ErrorCode.UPSTREAM_INVALID, "Agent 没有给出要求的结果", phase=Phase.RESULT
        )
    return AgentResult(output, tickets)


def model_name(name: str) -> str:
    """把带版本的名称转换成模型协议允许的函数名。

    Args:
        name: 工具或写动作名称。

    Returns:
        以下划线代替点号的名称。
    """
    return name.replace(".", "_")


def _read_tool(scope: RunScope, tool: Tool[Any, Any]) -> BaseTool:
    """把只读工具交给 Agent。

    Args:
        scope: 运行接口的实现。
        tool: 工具声明。

    Returns:
        Agent 使用的工具，返回内容经过 `model_view`。

    Raises:
        MisuseError: 工具没有声明用途说明或模型可见的内容。
    """
    view = tool.model_view
    if view is None or not tool.description:
        raise MisuseError(f"工具 {tool.name} 缺少 model_view 或 description，不能交给 Agent")

    async def call(**arguments: Any) -> str:
        """校验参数并调用工具。"""
        return await _explained(_call(arguments))

    async def _call(arguments: dict[str, Any]) -> str:
        """调用工具并转换返回内容。"""
        result = await scope.call(tool, tool.input.model_validate(arguments))
        return view(result).model_dump_json()

    return StructuredTool.from_function(
        coroutine=call,
        name=model_name(tool.name),
        description=tool.description,
        args_schema=tool.input,
    )


def _write_tool(scope: RunScope, action: Action[Any, Any], tickets: list[ActionTicket]) -> BaseTool:
    """把写动作交给 Agent。调用后只登记意图，不会执行。

    Args:
        scope: 运行接口的实现。
        action: 写动作声明。
        tickets: 保存提案凭证的列表。

    Returns:
        Agent 使用的工具。

    Raises:
        MisuseError: 写动作没有用途说明。
    """
    if not action.description:
        raise MisuseError(f"写动作 {action.name} 缺少 description，不能交给 Agent")

    async def call(**arguments: Any) -> str:
        """校验参数并登记意图。"""
        return await _explained(_propose(arguments))

    async def _propose(arguments: dict[str, Any]) -> str:
        """登记意图并说明当前状态。"""
        ticket = await scope.propose(action, action.input.model_validate(arguments))
        tickets.append(ticket)
        note = "已登记，尚未执行，不要告诉用户已经完成"
        return json.dumps({"state": ticket.state.value, "note": note}, ensure_ascii=False)

    return StructuredTool.from_function(
        coroutine=call,
        name=model_name(action.name),
        description=action.description,
        args_schema=action.input,
    )


async def _explained(call: Any) -> str:
    """执行工具，把模型可以自行处理的错误转换成说明。

    Args:
        call: 工具的协程。

    Returns:
        工具结果或错误说明。

    Raises:
        AgentWeftError: 权限、预算等模型无法处理的错误。
    """
    try:
        return str(await call)
    except AgentWeftError as error:
        if error.code not in _RECOVERABLE:
            raise
        return json.dumps({"error": error.code.value, "message": str(error)}, ensure_ascii=False)


register_harness_profile(
    _PROFILE,
    HarnessProfile(
        excluded_tools=_DEFAULT_TOOLS,
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    ),
)
