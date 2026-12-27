"""对工具调用的监督：登记有副作用的调用，中断后不重复执行；并把执行过程通知用户。

dcode 会给子 Agent 加上同样的中间件，因此委派出去的修改与命令也在监督之内。
"""

import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command
from pydantic import BaseModel

from agentweft.adapters.governed import delegate_name
from agentweft.contracts import EventKind, Run
from examples.coding.workspace import replace_file

# 重复执行没有副作用的工具：读取内容、与用户交互，或只改变对话本身。委派由子 Agent 的检查点恢复。
_REPEATABLE = frozenset(
    {"ls", "read_file", "glob", "grep", "fetch_url", "web_search", "js_eval", "ask_user", "task"}
    | {"write_todos", "update_goal", "compact_conversation"}
)
# 通知中每个参数最多包含的字符数。
_ARGUMENT_LIMIT = 2_000

# 执行一次工具调用的函数。
type Handler = Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]


# 一次有副作用的调用。
class Record(BaseModel):
    # 工具名。
    tool: str
    # 命令文本；不是执行命令时为空。
    command: str = ""
    # 修改的文件；不是 dcode 的文件工具时为空。
    path: str = ""
    # 开始时间，单位纳秒。
    started: int
    # 结束时间；中途中断时为 None。
    finished: int | None = None
    # 是否成功；中途中断时为 None。
    succeeded: bool | None = None
    # 命令的退出码。
    exit_code: int | None = None


def call_key(runtime: Any) -> str:
    """取得本次工具调用的稳定编号，恢复执行后不变。

    不使用模型给出的调用编号，部分模型服务会重复使用同一个编号。

    Args:
        runtime: 工具或流程的运行信息。

    Returns:
        检查点中的任务编号。

    Raises:
        RuntimeError: 不在流程中执行。
    """
    info = runtime.execution_info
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


class Ledger(AgentMiddleware[Any, Any, Any]):
    """登记有副作用的调用，每次最多执行一次。执行到一半时进程崩溃，恢复后告诉模型结果不明，由它检查现状。

    Attributes:
        directory: 保存记录的目录。
    """

    def __init__(self, directory: Path) -> None:
        """绑定目录。

        Args:
            directory: 保存记录的目录。
        """
        self.directory = directory

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Handler
    ) -> ToolMessage | Command[Any]:
        """执行前登记，执行后保存结果，已经登记过则不再执行。

        Args:
            request: 工具调用。
            handler: 执行工具的函数。

        Returns:
            工具结果。

        Raises:
            GraphBubbleUp: 工具内部停下等待用户。
        """
        name = request.tool_call["name"]
        if name in _REPEATABLE:
            return await handler(request)
        file = self.directory / f"{call_key(request.runtime)}.json"
        if file.exists():
            return refused(
                request,
                "上次执行在中途中断，不确定是否已经完成。请先检查现状，再决定是否重做。",
            )
        given = request.tool_call["args"]
        about = {"command": given.get("command", ""), "path": given.get("file_path", "")}
        record = Record(tool=name, **about, started=time.time_ns())
        replace_file(file, record.model_dump_json())
        try:
            result = await handler(request)
        except GraphBubbleUp:
            # 恢复后会从头执行，因此撤回登记。
            file.unlink()
            raise
        record.finished = time.time_ns()
        record.succeeded = not isinstance(result, ToolMessage) or result.status == "success"
        record.exit_code = _exit_code_of(result)
        replace_file(file, record.model_dump_json())
        return result

    def records(self) -> list[Record]:
        """列出本次任务中有副作用的调用，包括子 Agent 的。

        Returns:
            按开始时间排列的记录。
        """
        found = [Record.model_validate_json(item.read_text()) for item in self._files()]
        return sorted(found, key=lambda item: item.started)

    def _files(self) -> list[Path]:
        """列出全部记录文件。

        Returns:
            文件；没有登记过时为空。
        """
        return list(self.directory.glob("*.json"))


class Activity(AgentMiddleware[Any, Any, Any]):
    """把每次工具调用的开始与结束作为进度事件发送给用户，子 Agent 的调用带有它的名称 `agent`。

    委派期间需要审批时，恢复后会再次通知开始，编号 `call` 不变，客户端据此忽略重复的通知。

    Attributes:
        run: 运行接口。
        describe: 给出某些工具要展示的差异，以工具名为键。
    """

    def __init__(self, run: Run, describe: Mapping[str, Callable[[Any, Any, Any], str]]) -> None:
        """绑定一次执行。

        Args:
            run: 运行接口。
            describe: 给出某些工具要展示的差异，以工具名为键。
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
        about: dict[str, Any] = {"call": call_key(request.runtime), "tool": call["name"]}
        if agent := delegate_name(request.runtime.config.get("metadata", {})):
            about["agent"] = agent
        started = {**about, **self._content(request), "stage": "started"}
        await self.run.publish(EventKind.PROGRESS, started)
        result = await handler(request)
        finished = {**about, "stage": "finished"}
        if isinstance(result, ToolMessage):
            finished["succeeded"] = result.status == "success"
            if (code := _exit_code_of(result)) is not None:
                finished["exit_code"] = code
        await self.run.publish(EventKind.PROGRESS, finished)
        return result

    def _content(self, request: ToolCallRequest) -> dict[str, Any]:
        """得出要展示的内容。

        Args:
            request: 工具调用。

        Returns:
            差异，或截短后的参数。
        """
        call = request.tool_call
        if describe := self.describe.get(call["name"]):
            return {"diff": describe(call, request.state, request.runtime)}
        shown = {
            name: value[:_ARGUMENT_LIMIT] if isinstance(value, str) else value
            for name, value in call["args"].items()
        }
        return {"arguments": shown}


def _exit_code_of(result: ToolMessage | Command[Any]) -> int | None:
    """取得命令的退出码。

    Args:
        result: 工具结果。

    Returns:
        退出码；不是命令或没有执行时为 None。
    """
    artifact = getattr(result, "artifact", None)
    code = artifact.get("exit_code") if isinstance(artifact, dict) else None
    return code if isinstance(code, int) else None
