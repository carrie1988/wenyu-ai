"""证据文件的读写。写入后只有本人可读，内容可按摘要核对。

改编自 Harnessix evalkit，来源见仓库根目录 PROVENANCE.md。
"""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel, ValidationError

from agentweft_eval.contracts import Contract, Digest, ShortText
from agentweft_eval.digest import bytes_digest
from agentweft_eval.errors import EvaluationError


# 证据目录中一个文件的身份。
class FileRef(Contract):
    # 相对于证据目录的路径。
    path: ShortText
    # 写入时的内容摘要，读取时核对。
    digest: Digest


def read_bytes(path: Path) -> bytes:
    """读取一个文件。

    Args:
        path: 文件路径。

    Returns:
        完整内容。

    Raises:
        EvaluationError: 文件不存在或不可读。
    """
    try:
        return path.read_bytes()
    except OSError:
        raise EvaluationError("file_invalid", f"文件不存在或不可读: {path.name}") from None


def read_model[M: BaseModel](path: Path, model: type[M]) -> M:
    """读取并校验一份证据。

    Args:
        path: 文件路径。
        model: 证据类型。

    Returns:
        已校验的证据。

    Raises:
        EvaluationError: 文件不可读，或内容不符合该类型。
    """
    try:
        return model.model_validate_json(read_bytes(path))
    except ValidationError as error:
        problem = error.errors()[0]
        place = ".".join(map(str, problem["loc"])) or "整体"
        raise EvaluationError(
            "file_invalid", f"{path.name} 内容无效: {place} {problem['msg']}"
        ) from None


def write_text(path: Path, text: str) -> None:
    """原子写入一个只有本人可读的文件。读者只会看到旧内容或完整的新内容。

    Args:
        path: 目标路径，所在目录必须已存在。
        text: 完整内容。

    Raises:
        EvaluationError: 写入失败。
    """
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
            file.write(text.encode())
        os.replace(file.name, path)
    except OSError:
        raise EvaluationError("file_write_failed", f"写入失败: {path.name}") from None


def write_model(path: Path, model: BaseModel) -> None:
    """写入一份证据。

    Args:
        path: 目标路径。
        model: 证据内容。
    """
    write_text(path, model.model_dump_json(indent=2) + "\n")


def store(root: Path, relative: str, model: BaseModel) -> FileRef:
    """在证据目录中保存一个文件，并返回它的身份。

    Args:
        root: 证据目录。
        relative: 相对路径，上级目录必须已存在。
        model: 内容。

    Returns:
        文件身份。
    """
    write_model(root / relative, model)
    return FileRef(path=relative, digest=bytes_digest(read_bytes(root / relative)))


def load[M: BaseModel](root: Path, ref: FileRef, model: type[M]) -> M:
    """读取证据目录中的文件，并核对内容没有变化。

    Args:
        root: 证据目录。
        ref: 保存时得到的身份。
        model: 内容类型。

    Returns:
        已校验的内容。

    Raises:
        EvaluationError: 路径在证据目录之外，或内容与登记时不同。
    """
    path = root / ref.path
    if not path.resolve().is_relative_to(root.resolve()):
        raise EvaluationError("file_outside_root", "文件不在证据目录内")
    if bytes_digest(read_bytes(path)) != ref.digest:
        raise EvaluationError("file_changed", f"文件内容与登记时不同: {ref.path}")
    return read_model(path, model)
