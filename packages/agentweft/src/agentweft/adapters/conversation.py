"""用 Deep Agents 编写可恢复的多轮对话 Agent，例如编程 Agent。

与 `adapters.deepagents` 的区别：那里的自主节点给出一个结构化结果，中途崩溃时整个节点重跑；
这里由业务代码直接创建 Agent，自行决定工具、执行环境与审批，每一步都写入检查点。
"""

from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from uuid import UUID

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command

from agentweft.adapters.langgraph import run_graph, scope_of
from agentweft.adapters.resuming import AnyGraph
from agentweft.contracts import AgentWeftError, ErrorCode, Phase, Run


async def converse(
    run: Run,
    agent: AnyGraph,
    request: str | HumanMessage,
    *,
    continues: UUID | None = None,
    max_steps: int = 400,
    state: Mapping[str, Any] | None = None,
    **running: Any,
) -> Mapping[str, Any]:
    """执行一轮对话。中途崩溃或等待用户之后，从最近的检查点继续。

    每一轮是一个独立的任务，之前的任务不会被修改。因此从同一个任务继续两次，就得到两个互不影响的
    分支；取消一轮之后，也可以带着新的要求从被取消的任务继续。

    Args:
        run: 运行接口，必须是长任务。
        agent: 为本轮创建的 Agent，创建时传入 `checkpointer=checkpoints(run)`。
        request: 用户本轮的要求；带有图片等内容时传入 `HumanMessage`。
        continues: 接着哪个任务继续，保留它的全部状态；None 表示新对话。
        max_steps: 单次执行最多经过的步数。模型调用、一组工具调用与部分中间件各算一步。
        state: 随要求一起写入的其他状态，由 Agent 的中间件定义。
        running: 传给 `run_graph` 的其他参数，例如 `context` 与 `on_stream`。

    Returns:
        最终状态，`messages` 是包含本轮在内的全部消息，用 `this_turn` 取出本轮的部分。

    Raises:
        AgentWeftError: 执行失败，或内容压缩后仍超出模型的上下文长度。
    """
    message = HumanMessage(request) if isinstance(request, str) else request
    message = message.model_copy(update={"id": turn_id(run)})
    entry = {**(state or {}), "messages": [message]}
    try:
        values: Mapping[str, Any] = await run_graph(
            run, agent, entry, max_steps=max_steps, continues=continues, **running
        )
    except ContextOverflowError as error:
        raise AgentWeftError(
            ErrorCode.INVALID_INPUT, "内容超出模型的上下文长度，请缩短要求", phase=Phase.ADMISSION
        ) from error
    return values


def this_turn(run: Run, state: Mapping[str, Any]) -> list[AnyMessage]:
    """取出本轮的消息。

    Args:
        run: 运行接口。
        state: `converse` 的返回值。

    Returns:
        从用户本轮的要求开始的消息。
    """
    messages: list[AnyMessage] = state["messages"]
    start = next(index for index, item in enumerate(messages) if item.id == turn_id(run))
    return messages[start:]


def turn_id(run: Run) -> str:
    """生成用户本轮要求的消息编号，据此区分本轮与之前的消息。

    Args:
        run: 运行接口。

    Returns:
        消息编号。
    """
    return f"turn-{run.run_id}"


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
        """执行一次工具调用。工具内部停下等待用户时不计入，恢复后重新执行才计入。

        Args:
            request: 工具调用。
            handler: 执行工具的函数。

        Returns:
            工具结果。

        Raises:
            GraphBubbleUp: 工具内部停下等待用户。
        """
        scope, call = scope_of(self.run), request.tool_call
        with scope.services.tools.observed(scope.caller, call["name"]) as span:
            span.set_attributes(scope.caller.content(input=call["args"]))
            try:
                result = await handler(request)
                shown = result.content if isinstance(result, ToolMessage) else result
                span.set_attributes(scope.caller.content(output=shown))
                return result
            except GraphBubbleUp as waiting:
                pause = waiting
        scope.caller.meter.return_call()
        raise pause
