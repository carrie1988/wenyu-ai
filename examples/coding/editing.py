"""修改文件的工具：一次可以修改多个文件，要么全部生效，要么全部不改；审批时展示差异。"""

import difflib
import hashlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langgraph.types import Command
from pydantic import BaseModel, Field

from examples.coding.sandbox import FileUpdate, WorkspaceSandbox
from examples.coding.supervision import call_key, refused

# 工具名。
EDIT_FILES = "edit_files"
# 展示的差异最多包含的字符数。
_DIFF_LIMIT = 40_000


# 对一个文件的一处修改。
class FileEdit(BaseModel):
    # 操作类型。
    operation: Literal["create", "replace", "delete"] = Field(
        description="create 新建文件；replace 替换文件中的一段文字；delete 删除文件"
    )
    # 文件路径。
    path: str = Field(description="绝对路径，或相对工作目录的路径")
    # 原文。
    old_text: str = Field(
        default="",
        description="仅用于 replace：要替换的原文，必须与文件内容完全一致，并且在文件中只出现一次",
    )
    # 新文字。
    new_text: str = Field(default="", description="create 的文件内容，或 replace 的新文字")


# 工具参数。
class EditFilesInput(BaseModel):
    # 全部修改。
    edits: list[FileEdit] = Field(min_length=1, description="按顺序执行，有一项失败则全部不生效")


class EditError(ValueError):
    """修改无法执行，说明可以直接交给模型。"""


@dataclass(frozen=True, slots=True)
class Plan:
    """已经算好、尚未写入的修改。

    Attributes:
        updates: 每个文件修改前后的内容。
        cwd: 工作目录，差异中的路径相对它。
    """

    updates: tuple[FileUpdate, ...]
    cwd: Path

    def diff(self) -> str:
        """生成统一格式的差异。

        Returns:
            差异文本，过长时截断。
        """
        parts: list[str] = []
        for item in self.updates:
            path = item.path.removeprefix(f"{self.cwd}/")
            parts += difflib.unified_diff(
                _lines(item.before),
                _lines(item.after),
                fromfile="/dev/null" if item.before is None else f"a/{path}",
                tofile="/dev/null" if item.after is None else f"b/{path}",
            )
        text = "".join(line if line.endswith("\n") else f"{line}\n" for line in parts)
        return text if len(text) <= _DIFF_LIMIT else f"{text[:_DIFF_LIMIT]}\n…差异过长，已截断"

    def digest(self) -> str:
        """计算摘要，用来确认执行的内容与审批时一致。

        Returns:
            全部文件修改前后内容的摘要。
        """
        digest = hashlib.sha256()
        for item in self.updates:
            for part in (item.path.encode(), item.before or b"", item.after or b""):
                digest.update(hashlib.sha256(part).digest())
        return digest.hexdigest()


def _lines(content: bytes | None) -> list[str]:
    """把文件内容拆成行，用于计算差异。

    Args:
        content: 内容；None 表示文件不存在。

    Returns:
        保留换行符的各行。
    """
    return (content or b"").decode(errors="replace").splitlines(keepends=True)


async def plan_edits(sandbox: WorkspaceSandbox, edits: Sequence[FileEdit]) -> Plan:
    """计算修改结果，不写入文件。

    Args:
        sandbox: 执行环境，用来读取文件。
        edits: 全部修改。

    Returns:
        修改计划。

    Raises:
        EditError: 有一项无法执行。
    """
    paths = list(dict.fromkeys(str(sandbox.cwd / item.path) for item in edits))
    before: dict[str, bytes | None] = {}
    for found in await sandbox.adownload_files(paths):
        if found.error not in (None, "file_not_found"):
            raise EditError(f"不能修改 {found.path}: {found.error}")
        before[found.path] = found.content
    after = dict(before)
    for item in edits:
        path = str(sandbox.cwd / item.path)
        after[path] = _edited(item, after[path])
    updates = [FileUpdate(path, before[path], after[path]) for path in paths]
    if all(item.before == item.after for item in updates):
        raise EditError("这些修改不会改变任何内容")
    return Plan(tuple(updates), sandbox.cwd)


def _edited(edit: FileEdit, content: bytes | None) -> bytes | None:
    """执行一处修改。

    Args:
        edit: 修改。
        content: 当前内容；None 表示文件不存在。

    Returns:
        修改后的内容；删除时为 None。

    Raises:
        EditError: 无法执行。
    """
    if edit.operation == "create":
        if content is not None:
            raise EditError(f"{edit.path} 已经存在，请使用 replace")
        return edit.new_text.encode()
    if content is None:
        raise EditError(f"{edit.path} 不存在")
    if edit.operation == "delete":
        return None
    try:
        text = content.decode()
    except UnicodeDecodeError:
        raise EditError(f"{edit.path} 不是 UTF-8 文本，不能用本工具修改") from None
    old, new = edit.old_text, edit.new_text
    if "\r\n" in text:
        old, new = (part.replace("\r\n", "\n").replace("\n", "\r\n") for part in (old, new))
    if not old or (count := text.count(old)) == 0:
        raise EditError(f"{edit.path} 中没有找到 old_text，请先重新读取文件")
    if count > 1:
        raise EditError(f"old_text 在 {edit.path} 中出现了 {count} 次，请包含更多上下文")
    return text.replace(old, new).encode()


class FileEditing(AgentMiddleware[Any, Any, Any]):
    """提供 `edit_files` 工具，补充 dcode 每次只改一个文件的工具。

    在审批之前算好差异，无法执行的修改直接退回给模型，不打扰用户。必须放在审批中间件的外层。

    Attributes:
        sandbox: 执行环境。
        reviews: 保存每次修改的摘要的目录，恢复执行后据此发现文件在审批期间被改过。
        tools: 提供给 Agent 的工具。
    """

    def __init__(self, sandbox: WorkspaceSandbox, reviews: Path) -> None:
        """创建工具。

        Args:
            sandbox: 执行环境。
            reviews: 保存摘要的目录。
        """
        self.sandbox = sandbox
        self.reviews = reviews
        # 按任务编号保存：几个子 Agent 同时修改时，模型给出的调用编号可能相同。
        self._plans: dict[str, Plan] = {}
        self.tools: Sequence[BaseTool] = [
            StructuredTool.from_function(
                coroutine=self._edit_files,
                name=EDIT_FILES,
                description="一次新建、修改或删除多个文件，要么全部生效，要么全部不改。先读取再修改。",
                args_schema=EditFilesInput,
                handle_tool_error=True,
            )
        ]

    def describe(self, tool_call: Mapping[str, Any], state: Any, runtime: Any) -> str:
        """给出展示用的差异，形式符合审批中间件的要求。

        Args:
            tool_call: 未使用。
            state: 未使用。
            runtime: 运行信息，用来找到对应的修改。

        Returns:
            差异文本。
        """
        return self._plans[call_key(runtime)].diff()

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """计算差异，再交给审批与执行。

        Args:
            request: 工具调用。
            handler: 后续处理。

        Returns:
            工具结果。
        """
        if request.tool_call["name"] != EDIT_FILES:
            return await handler(request)
        try:
            edits = EditFilesInput.model_validate(request.tool_call["args"]).edits
            plan = await plan_edits(self.sandbox, edits)
        except ValueError as error:
            return refused(request, str(error))
        key = call_key(request.runtime)
        if not self._same_as_reviewed(key, plan.digest()):
            return refused(request, "文件在等待审批期间被修改过，请重新读取再提出修改")
        self._plans[key] = plan
        return await handler(request)

    def _same_as_reviewed(self, key: str, digest: str) -> bool:
        """首次见到一次修改时记下摘要，恢复执行时核对。

        Args:
            key: 本次工具调用的编号。
            digest: 当前算出的摘要。

        Returns:
            与首次算出的结果是否一致。
        """
        self.reviews.mkdir(mode=0o700, parents=True, exist_ok=True)
        saved = self.reviews / key
        if not saved.exists():
            saved.write_text(digest)
        return saved.read_text() == digest

    async def _edit_files(self, runtime: ToolRuntime, **_: Any) -> str:
        """写入已经算好并通过审批的修改。

        Args:
            runtime: 工具运行信息。
            _: 模型给出的参数，已经用来计算差异。

        Returns:
            给模型的说明。

        Raises:
            ToolException: 写入失败，文件没有变化。
        """
        plan = self._plans.pop(call_key(runtime))
        if problem := await self.sandbox.replace(plan.updates):
            raise ToolException(f"没有修改任何文件。{problem}")
        return "已修改: " + ", ".join(item.path for item in plan.updates)
