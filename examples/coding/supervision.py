"""对工具调用的监督：中断后不重复执行有副作用的调用，并把执行过程通知用户。"""

from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from agentweft.contracts import EventKind, Run

# 重复执行没有副作用的工具。
READ_ONLY = frozenset({"ls", "read_file", "glob", "grep", "write_todos", "ask_user"})
# 通知中每个参数最多包含的字符数。
_ARGUMENT_LIMIT = 2_000

# 执行一次工具调用的函数。
type Handler = Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]


def call_key(request: ToolCallRequest) -> str:
    """取得本次工具调用的稳定编号，恢复执行后不变。

    不使用模型给出的调用编号，部分模型服务会重复使用同一个编号。

    Args:
        request: 工具调用。

    Returns:
        检查点中的任务编号。

    Raises:
        RuntimeError: 不在流程中执行。
    """
    info = request.runtime.execution_info
    if info is None or not info.task_id:
        raise RuntimeError("工具调用没有任务编号")
    return str(info.task_id)


def refused(request: ToolCallRequest, reason: str) -> ToolMessage:
    """不执行工具，把原因告诉模型。

    Args:
        request: 工具调用。
        reason: 原因。

    Returns:
        工具结果。
    """
    return ToolMessage(
        reason,
        name=request.tool_call["name"],
        tool_call_id=str(request.tool_call["id"]),
        status="error",
    )


class Once(AgentMiddleware[Any, Any, Any]):
    """有副作用的调用最多执行一次。执行到一半时进程崩溃，恢复后告诉模型结果不明，由它检查现状。

    Attributes:
        started: 保存已开始的调用的目录。
    """

    def __init__(self, started: Path) -> None:
        """绑定目录。

        Args:
            started: 保存已开始的调用的目录。
        """
        self.started = started

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Handler
    ) -> ToolMessage | Command[Any]:
        """执行前登记，已经登记过则不再执行。

        Args:
            request: 工具调用。
            handler: 执行工具的函数。

        Returns:
            工具结果。
        """
        if request.tool_call["name"] in READ_ONLY:
            return await handler(request)
        self.started.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            (self.started / call_key(request)).touch(exist_ok=False)
        except FileExistsError:
            return refused(
                request,
                "上次执行在中途中断，不确定是否已经完成。请先检查现状，再决定是否重做。",
            )
        return await handler(request)


class Activity(AgentMiddleware[Any, Any, Any]):
    """把每次工具调用的开始与结束作为进度事件发送给用户。

    Attributes:
        run: 运行接口。
        describe: 生成修改文件的差异。
    """

    def __init__(self, run: Run, describe: Callable[[Mapping[str, Any]], str]) -> None:
        """绑定一次执行。

        Args:
            run: 运行接口。
            describe: 生成修改文件的差异。
        """
        self.run = run
        self.describe = describe

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Handler
    ) -> ToolMessage | Command[Any]:
        """执行工具并发送进度。

        Args:
            request: 工具调用。
            handler: 执行工具的函数。

        Returns:
            工具结果。
        """
        call = request.tool_call
        detail: dict[str, Any] = {"call": call["id"], "tool": call["name"]}
        if call["name"] == "edit_files":
            detail["diff"] = self.describe(call)
        else:
            detail["arguments"] = {
                name: value if not isinstance(value, str) else value[:_ARGUMENT_LIMIT]
                for name, value in call["args"].items()
            }
        await self.run.publish(EventKind.PROGRESS, {**detail, "stage": "started"})
        result = await handler(request)
        finished: dict[str, Any] = {"call": call["id"], "tool": call["name"], "stage": "finished"}
        if isinstance(result, ToolMessage):
            finished["succeeded"] = result.status == "success"
            if exit_code_of(result) is not None:
                finished["exit_code"] = exit_code_of(result)
        await self.run.publish(EventKind.PROGRESS, finished)
        return result


def exit_code_of(message: ToolMessage) -> int | None:
    """取得命令的退出码。

    Args:
        message: 工具结果。

    Returns:
        退出码；不是命令或没有执行时为 None。
    """
    artifact = message.artifact
    code = artifact.get("exit_code") if isinstance(artifact, dict) else None
    return code if isinstance(code, int) else None
