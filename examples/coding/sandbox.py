"""执行环境：Agent 的全部文件操作与命令都在同一个沙箱内进行，不存在绕过沙箱的读写路径。"""

import asyncio
import base64
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from examples.coding.confinement import Boundary, Confine
from examples.coding.processes import SHELL, Completed, run_process

# 文件读写脚本的时限，单位秒。
_TRANSFER_TIMEOUT_S = 60.0
# 文件读写脚本最多返回的字节数。
_TRANSFER_LIMIT = 64 * 1024 * 1024
# 超时命令的退出码，与 coreutils 的 `timeout` 一致。
_TIMED_OUT = 124

# 读取文件。输入为路径列表，输出为内容或错误的列表。
_READ_SCRIPT = """
import base64, json, os, sys
def read(path):
    try:
        if os.path.isdir(path):
            return {"error": "is_directory"}
        if os.path.exists(path) and not os.path.isfile(path):
            return {"error": "permission_denied"}
        with open(path, "rb") as file:
            return {"content": base64.b64encode(file.read()).decode()}
    except FileNotFoundError:
        return {"error": "file_not_found"}
    except PermissionError:
        return {"error": "permission_denied"}
    except OSError as error:
        return {"error": error.strerror or "read_failed"}
print(json.dumps([read(path) for path in json.load(sys.stdin)]))
"""

# 一次写入多个文件：先核对全部文件没有变化，再写好全部临时文件，最后逐个替换；中途失败时还原。
_WRITE_SCRIPT = """
import base64, json, os, sys, tempfile
def current(path):
    try:
        with open(path, "rb") as file:
            return file.read()
    except FileNotFoundError:
        return None
def stage(path, content, mode):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handle, name = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".agentweft-")
    with os.fdopen(handle, "wb") as file:
        file.write(content)
    os.chmod(name, mode)
    return name
def put(path, content, mode):
    if content is None:
        os.unlink(path)
    else:
        os.replace(stage(path, content, mode), path)
def decoded(text):
    return None if text is None else base64.b64decode(text)
umask = os.umask(0)
os.umask(umask)
done = []
path = ""
try:
    plan = []
    for item in json.load(sys.stdin):
        path = os.path.realpath(item["path"])
        before = current(path)
        if item["checked"] and before != decoded(item["before"]):
            print(json.dumps({"error": "changed", "path": item["path"]}))
            sys.exit()
        mode = 0o666 & ~umask if before is None else os.stat(path).st_mode & 0o7777
        plan.append((path, before, decoded(item["after"]), mode))
    for path, before, after, mode in plan:
        put(path, after, mode)
        done.append((path, before, mode))
    print("{}")
except OSError as error:
    for changed, before, mode in reversed(done):
        put(changed, before, mode)
    print(json.dumps({"error": error.strerror or "write_failed", "path": path}))
"""


@dataclass(frozen=True, slots=True)
class FileUpdate:
    """一个文件的修改。

    Attributes:
        path: 绝对路径。
        before: 修改前的内容；None 表示文件不存在。
        after: 修改后的内容；None 表示删除。
    """

    path: str
    before: bytes | None
    after: bytes | None


class WorkspaceSandbox(BaseSandbox):
    """在系统沙箱中执行命令与读写文件，供 dcode 使用。

    Attributes:
        boundary: 沙箱边界。
        cwd: 命令的工作目录。
        timeout_s: 命令的默认时限，单位秒。
    """

    # 输出较多时在沙箱内保存完整内容，只把开头与结尾交给模型。
    enable_capture_offload = True
    # 搜索时跳过的目录。
    grep_exclude_dirs = (".git", "node_modules", ".venv", "__pycache__")

    def __init__(
        self, boundary: Boundary, cwd: Path, confine: Confine, timeout_s: float = 600
    ) -> None:
        """绑定边界。

        Args:
            boundary: 沙箱边界。
            cwd: 命令的工作目录，必须在工作区内。
            confine: 系统沙箱。
            timeout_s: 命令的默认时限，单位秒。
        """
        self.boundary = boundary
        self.cwd = cwd
        self.timeout_s = timeout_s
        self._confine = confine

    @property
    def id(self) -> str:
        """沙箱标识。"""
        return str(self.boundary.workspace)

    async def prepare(self) -> None:
        """创建私有目录，并确认沙箱与辅助脚本可以运行。

        Raises:
            AgentWeftError: 沙箱无法启动。此时不得改为直接执行命令。
        """
        private = self.boundary.private
        for path in (private / "tmp", private / "cache", private / "output", self.boundary.memory):
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        result = await self.aexecute("python3 -c 'print(1)'", timeout=30)
        if result.exit_code != 0:
            raise AgentWeftError(
                ErrorCode.UNSUPPORTED,
                f"沙箱无法启动，或其中没有 python3: {result.output[:300]}",
                phase=Phase.ADMISSION,
            )

    def confined(self, command: Sequence[str]) -> list[str]:
        """得到在沙箱内启动某个程序的命令，用于长期运行的工具服务。

        Args:
            command: 程序与参数。

        Returns:
            实际执行的命令。
        """
        return list(self._confine(self.boundary, self.cwd, command))

    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,  # noqa: ASYNC109 - 上游接口规定的参数名
    ) -> ExecuteResponse:
        """执行一条命令。

        Args:
            command: 命令文本，由 bash 解释。
            timeout: 时限，单位秒；None 或 0 表示默认值。

        Returns:
            合并了标准错误的输出与退出码。
        """
        limit = timeout or self.timeout_s
        done = await self._run([*SHELL, command], timeout_s=limit)
        text = done.output.decode(errors="replace")
        if done.exit_code is None:
            text += f"\n[命令超过 {limit:g} 秒，已连同它启动的进程一起结束]"
        code = _TIMED_OUT if done.exit_code is None else done.exit_code
        return ExecuteResponse(output=text, exit_code=code, truncated=done.truncated)

    async def replace(self, updates: Sequence[FileUpdate], *, checked: bool = True) -> str | None:
        """一次修改多个文件，有一项失败则全部不改。

        Args:
            updates: 全部修改。
            checked: 是否确认文件仍与 `before` 相同。

        Returns:
            失败原因；成功时为 None。
        """
        items = [
            {
                "path": item.path,
                "checked": checked,
                "before": _encoded(item.before),
                "after": _encoded(item.after),
            }
            for item in updates
        ]
        result = await self._script(_WRITE_SCRIPT, items)
        if "error" not in result:
            return None
        if result["error"] == "changed":
            return f"{result['path']} 在读取之后被修改过，请重新读取再修改"
        return f"{result['path']}: {result['error']}"

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """写入文件，覆盖已有内容。

        Args:
            files: 路径与内容。

        Returns:
            每个文件的结果。
        """
        updates = [FileUpdate(path, None, content) for path, content in files]
        problem = await self.replace(updates, checked=False)
        return [FileUploadResponse(path=path, error=problem) for path, _ in files]

    async def adownload_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """读取文件。

        Args:
            paths: 路径。

        Returns:
            每个文件的内容或错误。
        """
        return [
            FileDownloadResponse(
                path=path,
                content=base64.b64decode(item["content"]) if "content" in item else None,
                error=item.get("error"),
            )
            for path, item in zip(paths, await self._script(_READ_SCRIPT, paths), strict=True)
        ]

    async def _script(self, script: str, data: Any) -> Any:
        """执行一段文件读写脚本。

        Args:
            script: Python 脚本，从标准输入读取 JSON，输出 JSON。
            data: 输入。

        Returns:
            输出。

        Raises:
            AgentWeftError: 脚本没有正常结束。
        """
        done = await self._run(
            ["python3", "-I", "-c", script],
            timeout_s=_TRANSFER_TIMEOUT_S,
            stdin=json.dumps(data).encode(),
            output_limit=_TRANSFER_LIMIT,
            keep_stderr=False,
        )
        if done.exit_code != 0 or done.truncated:
            raise AgentWeftError(ErrorCode.INTERNAL, "沙箱内的文件读写失败", phase=Phase.UPSTREAM)
        return json.loads(done.output)

    async def _run(self, command: Sequence[str], **options: Any) -> Completed:
        """在沙箱内启动进程。

        Args:
            command: 程序与参数。
            options: 传给 `run_process` 的选项。

        Returns:
            进程的结果。
        """
        return await run_process(
            self.confined(command), cwd=self.cwd, env=self.boundary.environment(), **options
        )

    # 以下同步方法由 dcode 的评审工具在线程中调用，不能在事件循环中使用。
    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """`aexecute` 的同步版本。

        Args:
            command: 命令文本。
            timeout: 时限，单位秒。

        Returns:
            输出与退出码。
        """
        return asyncio.run(self.aexecute(command, timeout=timeout))

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """`aupload_files` 的同步版本。

        Args:
            files: 路径与内容。

        Returns:
            每个文件的结果。
        """
        return asyncio.run(self.aupload_files(files))

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """`adownload_files` 的同步版本。

        Args:
            paths: 路径。

        Returns:
            每个文件的内容或错误。
        """
        return asyncio.run(self.adownload_files(paths))


def _encoded(content: bytes | None) -> str | None:
    """编码文件内容。

    Args:
        content: 内容；None 表示文件不存在。

    Returns:
        Base64 文本。
    """
    return None if content is None else base64.b64encode(content).decode()
