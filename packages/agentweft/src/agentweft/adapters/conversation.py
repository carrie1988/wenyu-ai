"""用 Deep Agents 编写可恢复的多轮对话 Agent，例如编程 Agent。

与 `adapters.deepagents` 的区别：那里的自主节点只能使用声明过的工具，中途崩溃时整个节点重跑；
这里由业务代码直接调用 `create_deep_agent`，自行决定工具、执行环境与审批，每一步都写入检查点。
"""

from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from uuid import UUID

from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from agentweft.adapters.langgraph import earlier_state, run_graph, scope_of
from agentweft.contracts import AgentWeftError, ErrorCode, Phase, Run


async def converse(
    run: Run,
    agent: CompiledStateGraph[Any, Any, Any, Any],
    request: str,
    *,
    continues: UUID | None = None,
    max_steps: int = 400,
) -> Mapping[str, Any]:
    """执行一轮对话。中途崩溃或等待用户之后，从最近的检查点继续。

    每一轮是一个独立的任务，之前的任务不会被修改。因此从同一个任务继续两次，就得到两个互不影响的
    分支；取消一轮之后，也可以带着新的要求从被取消的任务继续。

    Args:
        run: 运行接口，必须是长任务。
        agent: 为本轮创建的 Agent。调用 `create_deep_agent` 时传入 `context_schema=FlowContext`
            与 `checkpointer=checkpoints(run)`。
        request: 用户本轮的要求。
        continues: 接着哪个任务继续；None 表示新对话。
        max_steps: 单次执行最多经过的步数。模型调用、一组工具调用与部分中间件各算一步。

    Returns:
        最终状态，`messages` 是包含本轮在内的全部消息。

    Raises:
        AgentWeftError: 执行失败，或内容压缩后仍超出模型的上下文长度。
    """
    history: list[AnyMessage] = []
    if continues:
        history = _visible_messages(await earlier_state(run, agent, continues))
    state = {"messages": [*history, HumanMessage(request)]}
    try:
        return await run_graph(run, agent, state, max_steps=max_steps)
    except ContextOverflowError as error:
        raise AgentWeftError(
            ErrorCode.INVALID_INPUT, "内容超出模型的上下文长度，请缩短要求", phase=Phase.ADMISSION
        ) from error


def _visible_messages(state: Mapping[str, Any]) -> list[AnyMessage]:
    """取得模型当时能看到的消息。历史被压缩过时，由摘要与其后的消息组成。

    Args:
        state: 之前任务的状态。

    Returns:
        消息列表。
    """
    messages: list[AnyMessage] = state.get("messages", [])
    event = state.get(SUMMARIZATION_EVENT_KEY)
    if not event:
        return messages
    kept_from = event["cutoff_index"]
    for index, message in enumerate(messages):
        if message.id and message.id == event.get("cutoff_message_id"):
            kept_from = index
    return [event["summary_message"], *messages[kept_from:]]


class KernelTools(AgentMiddleware[Any, Any, Any]):
    """让 Agent 的全部工具计入本次执行的预算与观测，包括第三方库自带的工具。

    Attributes:
        run: 运行接口。
    """

    def __init__(self, run: Run) -> None:
        """绑定一次执行。

        Args:
            run: 运行接口。
        """
        self.run = run

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """执行一次工具调用。

        Args:
            request: 工具调用。
            handler: 执行工具的函数。

        Returns:
            工具结果。
        """
        scope = scope_of(self.run)
        with scope.services.tools.observed(scope.caller, request.tool_call["name"]):
            return await handler(request)
