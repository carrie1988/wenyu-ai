"""工作区：定位目录、保证同一时刻只有一个任务在修改，并记录每轮任务的修改供查看与撤销。"""

import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from agentweft.adapters.dcode_hosting import Profile
from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from examples.coding.confinement import Boundary, host_environment
from examples.coding.contracts import Change, Settings
from examples.coding.processes import run_process

# 等待其他任务释放工作区的最长时间，单位秒。
_LOCK_WAIT_S = 30.0
# 检查工作区是否已经释放的间隔，单位秒。
_LOCK_POLL_S = 0.2
# 快照命令的时限，单位秒。
_GIT_TIMEOUT_S = 300.0
# 快照命令的输出上限，单位字节；差异超过时不能撤销。
_GIT_OUTPUT_LIMIT = 256 * 1024 * 1024
# 快照与任务状态的保留天数，之后不能再撤销。
_KEEP_DAYS = 30
# 快照中不保存的内容：凭据，以及工具生成、随时可以重新生成的目录。
_NEVER_SAVED = (
    ".[eE][nN][vV]",
    ".[eE][nN][vV].*",
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".venv/",
    "node_modules/",
)
# 可以作为目录名的用户编号。
_USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*")


def _rejected(message: str, code: ErrorCode = ErrorCode.INVALID_INPUT) -> AgentWeftError:
    """生成拒绝执行的错误。

    Args:
        message: 说明。
        code: 错误码。

    Returns:
        错误。
    """
    return AgentWeftError(code, message, phase=Phase.ADMISSION)


@dataclass(frozen=True, slots=True)
class Workspace:
    """一个工作区。

    Attributes:
        path: 工作区目录，已解析符号链接。
        state: 本工作区的状态目录，在工作区之外，命令不能修改。
        boundary: 沙箱边界。
    """

    path: Path
    state: Path
    boundary: Boundary

    @classmethod
    def locate(cls, settings: Settings, user: str, name: str) -> Workspace:
        """定位工作区，确认它在允许的根目录之内。

        Args:
            settings: 实例参数。
            user: 用户编号。
            name: 工作区，相对根目录。

        Returns:
            工作区。

        Raises:
            AgentWeftError: 工作区不存在或超出根目录。
            ValueError: 根目录包含用户目录，会使沙箱内的开发工具不可用。
        """
        if not _USER.fullmatch(user):
            raise _rejected("用户编号不能用作目录名", ErrorCode.FORBIDDEN)
        shared, _, _ = settings.root.partition("{user}")
        root = Path(settings.root.replace("{user}", user)).expanduser().resolve()
        home, states = Path.home().resolve(), Path(settings.state).expanduser().resolve()
        if home.is_relative_to(root):
            raise ValueError("工作区的根目录不能包含用户目录")
        path = subdirectory(root, name)
        state = states / _digest(str(path))
        profile = Profile.of(assistant_id(user))
        boundary = Boundary(
            workspace=path,
            private=state / "private",
            memory=profile.own,
            plugins=profile.plugins,
            hidden=(Path(shared).expanduser().resolve(), states, profile.root),
            home=home,
            loopback=settings.loopback,
        )
        return cls(path, state, boundary)

    def run_directory(self, run_id: UUID) -> Path:
        """某个任务的状态目录。

        Args:
            run_id: 任务编号。

        Returns:
            目录，可能还不存在。
        """
        return self.state / "runs" / str(run_id)

    def discard_expired(self) -> None:
        """删除过期的任务状态与命令输出。"""
        limit = time.time() - _KEEP_DAYS * 86_400
        for parent in (self.state / "runs", self.boundary.private / "output"):
            for item in parent.iterdir() if parent.is_dir() else ():
                if item.lstat().st_mtime < limit:
                    shutil.rmtree(item, ignore_errors=True)

    @asynccontextmanager
    async def locked(self) -> AsyncIterator[None]:
        """独占工作区。进程崩溃时由系统释放，等待审批期间不占用。

        Yields:
            独占期间。

        Raises:
            AgentWeftError: 另一个任务一直没有释放。
        """
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.state / "lock").open("w") as handle:
            for _ in range(int(_LOCK_WAIT_S / _LOCK_POLL_S)):
                with contextlib.suppress(BlockingIOError):
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                await asyncio.sleep(_LOCK_POLL_S)
            else:
                raise _rejected("工作区正在被另一个任务使用", ErrorCode.CONFLICT)
            yield


def assistant_id(user: str) -> str:
    """得出用户在 dcode 中的名称，记忆、Skill 与子 Agent 按它分开存放。

    Args:
        user: 用户编号。

    Returns:
        只含字母、数字、下划线与连字符的名称，不同用户不会相同。
    """
    return f"{re.sub(r'[^A-Za-z0-9_-]', '-', user)}-{_digest(user)}"


def _digest(text: str) -> str:
    """计算简短的摘要，用作目录名。

    Args:
        text: 文字。

    Returns:
        16 个字符。
    """
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def refuse_links_outside(root: Path, *names: str) -> None:
    """确认其中没有指向别处的符号链接。用于由本进程直接读写、不经过沙箱的文件，例如子 Agent 的定义。

    Args:
        root: 不允许离开的目录，已解析符号链接。
        names: 要检查的文件或目录，相对 `root`。

    Raises:
        AgentWeftError: 有符号链接指向 `root` 之外。
    """
    for name in names:
        for path in (root / name, *(root / name).rglob("*")):
            if not path.resolve().is_relative_to(root):
                raise _rejected(f"不允许使用指向其他位置的符号链接: {path}")


def replace_file(file: Path, text: str) -> None:
    """保存文件。中途崩溃时保留原来的内容。

    Args:
        file: 位置，上级目录不存在时创建。
        text: 内容。
    """
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = file.with_suffix(".tmp")
    temporary.write_text(text)
    os.replace(temporary, file)


def subdirectory(parent: Path, name: str) -> Path:
    """得到一个下级目录，不允许经符号链接离开上级目录。

    Args:
        parent: 上级目录，已解析符号链接。
        name: 相对路径。

    Returns:
        已解析符号链接的目录。

    Raises:
        AgentWeftError: 不存在或超出上级目录。
    """
    path = (parent / name).resolve()
    if not path.is_relative_to(parent) or not path.is_dir():
        raise _rejected(f"目录不存在或不允许使用: {name}")
    return path


class Snapshots:
    """用独立的 Git 仓库保存工作区快照，不影响用户自己的仓库。

    遵守工作区中的 `.gitignore`，并且始终不保存 `.env` 与可以重新生成的内容。

    Attributes:
        workspace: 工作区目录。
        store: 快照仓库。
    """

    def __init__(self, workspace: Workspace) -> None:
        """绑定工作区。

        Args:
            workspace: 工作区。
        """
        self.workspace = workspace.path
        self.store = workspace.state / "snapshots"

    async def take(self) -> str:
        """保存当前内容。

        Returns:
            快照编号；内容相同则编号相同。
        """
        if not (self.store / "HEAD").exists():
            await self._git("init", "--quiet")
            await self._git("config", "gc.pruneExpire", f"{_KEEP_DAYS}.days.ago")
            await self._git("config", "gc.autoDetach", "false")
        (self.store / "info" / "exclude").write_text("\n".join(_NEVER_SAVED))
        await self._git("add", "--all", "--", ".")
        await self._git("gc", "--auto", "--quiet")
        return (await self._git("write-tree")).decode().strip()

    async def changes(self, before: str, after: str) -> list[Change]:
        """比较两个快照。

        Args:
            before: 较早的快照。
            after: 较晚的快照。

        Returns:
            有变化的文件。
        """
        output = await self._git("diff", "--name-status", "--no-renames", "-z", before, after)
        fields = output.decode(errors="surrogateescape").split("\0")[:-1]
        return [
            Change(path=path, status=status)
            for status, path in zip(fields[::2], fields[1::2], strict=True)
        ]

    async def revert(self, before: str, after: str) -> None:
        """把 `before` 到 `after` 之间的修改还原到工作区。有一个文件不能还原时全部不改。

        Args:
            before: 较早的快照。
            after: 较晚的快照。
        """
        options = ("--binary", "--full-index", "--no-renames", "--no-ext-diff", "--no-textconv")
        patch = await self._git("diff", *options, before, after)
        if patch:
            await self._git("apply", "--reverse", "--whitespace=nowarn", "-", stdin=patch)

    async def _git(self, *arguments: str, stdin: bytes = b"") -> bytes:
        """执行 Git。不读取用户与系统配置，因此工作区中的内容不能使它执行其他程序。

        Args:
            arguments: 子命令与参数。
            stdin: 标准输入。

        Returns:
            标准输出。

        Raises:
            AgentWeftError: 执行失败。
        """
        self.store.mkdir(mode=0o700, parents=True, exist_ok=True)
        isolated = {
            "HOME": str(self.store),
            "XDG_CONFIG_HOME": str(self.store),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_DIR": str(self.store),
            "GIT_WORK_TREE": str(self.workspace),
        }
        done = await run_process(
            ["git", *arguments],
            cwd=self.workspace,
            env=host_environment() | isolated,
            timeout_s=_GIT_TIMEOUT_S,
            stdin=stdin,
            output_limit=_GIT_OUTPUT_LIMIT,
            keep_stderr=False,
        )
        if done.exit_code != 0 or done.truncated:
            raise AgentWeftError(
                ErrorCode.INTERNAL, f"保存工作区快照失败: git {arguments[0]}", phase=Phase.UPSTREAM
            )
        return done.output


class Journal:
    """一个任务对工作区的修改。

    等待审批期间用户可能自己修改文件，因此按每次执行分段记录，撤销时不会带上用户的修改。

    Attributes:
        snapshots: 快照仓库。
        file: 分段记录的位置。
    """

    def __init__(self, workspace: Workspace, run_id: UUID) -> None:
        """绑定一个任务。

        Args:
            workspace: 工作区。
            run_id: 任务编号。
        """
        self.snapshots = Snapshots(workspace)
        self.file = workspace.run_directory(run_id) / "changes.json"

    @asynccontextmanager
    async def recorded(self) -> AsyncIterator[None]:
        """记录一段执行期间的修改。成功、失败、等待审批或取消时都会记录。

        开始时先登记，因此进程崩溃后，恢复执行时会把崩溃前的修改一并计入。

        Yields:
            执行期间。
        """
        segments, before = self._load(), await self.snapshots.take()
        if segments and segments[-1][1] in ("", before):
            before = segments.pop()[0]
        self._save([*segments, [before, ""]])
        try:
            yield
        finally:
            self._save([*segments, [before, await self.snapshots.take()]])

    async def changes(self) -> list[Change]:
        """列出本任务修改过的文件。

        Returns:
            有变化的文件，每个文件一项。
        """
        found: dict[str, Change] = {}
        for before, after in self._load():
            if not after:
                continue
            found |= {item.path: item for item in await self.snapshots.changes(before, after)}
        return sorted(found.values(), key=lambda item: item.path)

    async def undo(self) -> list[Change]:
        """撤销本任务的全部修改。之后又有人改过同一文件时，全部不撤销。

        Returns:
            已恢复的文件。

        Raises:
            AgentWeftError: 没有可以撤销的修改，或文件之后又被修改过。
        """
        if any(not after for _, after in self._load()):
            raise _rejected("任务中途中断，不能确定它修改了哪些文件", ErrorCode.CONFLICT)
        restored = await self.changes()
        if not restored:
            raise _rejected("这个任务没有可以撤销的修改", ErrorCode.NOT_FOUND)
        started = await self.snapshots.take()
        try:
            for before, after in reversed(self._load()):
                await self._undo_segment(before, after)
        except AgentWeftError:
            await self.snapshots.revert(started, await self.snapshots.take())
            raise
        self.file.unlink()
        return restored

    async def _undo_segment(self, before: str, after: str) -> None:
        """撤销一段修改。

        Args:
            before: 该段开始时的快照。
            after: 该段结束时的快照。

        Raises:
            AgentWeftError: 文件之后又被修改过。
        """
        current = await self.snapshots.take()
        ours = {item.path for item in await self.snapshots.changes(before, after)}
        later = {item.path for item in await self.snapshots.changes(after, current)}
        if conflicts := sorted(ours & later):
            raise _rejected(f"文件之后又被修改过: {', '.join(conflicts[:10])}", ErrorCode.CONFLICT)
        await self.snapshots.revert(before, after)

    def _load(self) -> list[list[str]]:
        """读取分段记录。

        Returns:
            每段开始与结束的快照；空的结束快照表示执行中断。
        """
        return json.loads(self.file.read_text()) if self.file.exists() else []

    def _save(self, segments: list[list[str]]) -> None:
        """保存分段记录。

        Args:
            segments: 全部分段。
        """
        replace_file(self.file, json.dumps(segments))
