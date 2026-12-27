"""把执行环境中的一个目录当作根目录，供只应看到该目录的功能使用，例如评审与历史存档。"""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import PurePosixPath
from typing import Any

from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)


class RootedBackend(BackendProtocol):
    """只能访问一个目录的文件工具，路径以该目录为根，不能执行命令。

    只实现同步方法：异步方法由上游在线程中调用它们，而 dcode 的评审工具只使用同步方法。

    Attributes:
        backend: 实际读写文件的执行环境。
        root: 作为根的目录，是执行环境中的绝对路径。
    """

    def __init__(self, backend: BackendProtocol, root: str) -> None:
        """绑定目录。

        Args:
            backend: 实际读写文件的执行环境。
            root: 作为根的目录。
        """
        self.backend = backend
        self.root = PurePosixPath(root)

    def ls(self, path: str) -> LsResult:
        """列出目录。

        Args:
            path: 目录。

        Returns:
            目录中的条目。
        """
        found = self.backend.ls(self._inner(path))
        return replace(found, entries=self._shown(found.entries))

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """读取文件。

        Args:
            file_path: 文件。
            offset: 跳过的行数。
            limit: 最多读取的行数。

        Returns:
            文件内容。
        """
        return self.backend.read(self._inner(file_path), offset, limit)

    def grep(
        self, pattern: str, path: str | None = None, glob: str | None = None, **options: Any
    ) -> GrepResult:
        """搜索文件内容。

        Args:
            pattern: 要查找的文字。
            path: 目录；None 表示整个根目录。
            glob: 文件名规则。
            options: 其他选项，例如最多返回的条数。

        Returns:
            匹配的行。
        """
        found = self.backend.grep(pattern, self._inner(path or "/"), glob, **options)
        return replace(found, matches=self._shown(found.matches))

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        """按文件名查找。

        Args:
            pattern: 文件名规则。
            path: 目录；None 表示整个根目录。

        Returns:
            匹配的文件。
        """
        found = self.backend.glob(pattern, self._inner(path or "/"))
        return replace(found, matches=self._shown(found.matches))

    def write(self, file_path: str, content: str) -> WriteResult:
        """新建文件。

        Args:
            file_path: 文件。
            content: 内容。

        Returns:
            结果。
        """
        done = self.backend.write(self._inner(file_path), content)
        return replace(done, path=done.path and file_path)

    def edit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        """替换文件中的文字。

        Args:
            file_path: 文件。
            old_string: 原文。
            new_string: 新文字。
            replace_all: 是否替换全部。

        Returns:
            结果。
        """
        done = self.backend.edit(self._inner(file_path), old_string, new_string, replace_all)
        return replace(done, path=done.path and file_path)

    def delete(self, file_path: str) -> DeleteResult:
        """删除文件。

        Args:
            file_path: 文件。

        Returns:
            结果。
        """
        done = self.backend.delete(self._inner(file_path))
        return replace(done, path=done.path and file_path)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """写入文件。

        Args:
            files: 路径与内容。

        Returns:
            每个文件的结果。
        """
        inner = [(self._inner(path), content) for path, content in files]
        done = self.backend.upload_files(inner)
        return [replace(item, path=path) for item, (path, _) in zip(done, files, strict=True)]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """读取文件的原始内容。

        Args:
            paths: 路径。

        Returns:
            每个文件的内容或错误。
        """
        found = self.backend.download_files([self._inner(path) for path in paths])
        return [replace(item, path=path) for item, path in zip(found, paths, strict=True)]

    def _inner(self, path: str) -> str:
        """转换成执行环境中的路径。

        Args:
            path: 以根目录为起点的路径。

        Returns:
            执行环境中的绝对路径。

        Raises:
            ValueError: 路径试图离开根目录。
        """
        relative = PurePosixPath("/", path).relative_to("/")
        if ".." in relative.parts:
            raise ValueError(f"路径不能包含 ..: {path}")
        return str(self.root / relative)

    def _shown[Item: Mapping[str, Any]](self, items: list[Item] | None) -> Any:
        """把结果中的路径转换成以根目录为起点的路径。

        Args:
            items: 目录条目或匹配结果。

        Returns:
            转换后的结果，不含根目录之外的条目。
        """
        if items is None:
            return None
        return [
            {**item, "path": f"/{PurePosixPath(item['path']).relative_to(self.root)}"}
            for item in items
            if PurePosixPath(item["path"]).is_relative_to(self.root)
        ]
