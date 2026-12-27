"""写入数据库的 JSON。提前拒绝 PostgreSQL 不能保存的内容，并指出它在哪个字段。

业务数据不做替换：写动作的参数与摘要必须和业务代码给出的完全一致。
"""

import json
import math
import re
from typing import Any

from agentweft.contracts import AgentWeftError, ErrorCode, Phase

# JSON 文本中的空字符。前面有奇数个反斜杠时是普通文字，不算。
_NUL = re.compile(r"(?<!\\)(?:\\\\)*\\u0000")


class UnstorableError(AgentWeftError):
    """内容含有不能保存为 JSON 的值：NaN、Infinity、空字符或不完整的 Unicode。"""

    def __init__(self, where: str) -> None:
        """创建错误。

        Args:
            where: 字段位置，不含内容。
        """
        super().__init__(
            ErrorCode.INVALID_INPUT,
            f"{where} 含有不能保存为 JSON 的值（NaN、Infinity、空字符或不完整的 Unicode）",
            phase=Phase.ADMISSION,
        )


def encode(value: Any) -> bytes:
    """转换成可以存入 jsonb 的文本。

    Args:
        value: JSON 值。

    Returns:
        UTF-8 编码的 JSON。

    Raises:
        UnstorableError: 含有不能保存的值。
    """
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        encoded = text.encode()
    except ValueError:
        raise UnstorableError(_locate(value) or "内容") from None
    if "\\u0000" in text and _NUL.search(text):
        raise UnstorableError(_locate(value) or "内容")
    return encoded


def displayable(text: str) -> str:
    """替换数据库不能保存的字符。只用于显示的文字，例如模型输出与错误说明。

    Args:
        text: 原文。

    Returns:
        可以保存的文字。
    """
    return text.replace("\x00", "\N{REPLACEMENT CHARACTER}").encode(errors="replace").decode()


def _locate(value: Any, path: str = "$") -> str | None:
    """找出第一个不能保存的值。

    Args:
        value: JSON 值。
        path: 当前位置。

    Returns:
        形如 `$.rows.3.average` 的位置；没有问题时为 None。
    """
    if isinstance(value, dict):
        items = ((f"{path}.{key}", item) for key, item in value.items())
    elif isinstance(value, list | tuple):
        items = ((f"{path}.{index}", item) for index, item in enumerate(value))
    elif isinstance(value, float):
        return None if math.isfinite(value) else path
    elif isinstance(value, str):
        broken = "\x00" in value or any("\ud800" <= letter <= "\udfff" for letter in value)
        return path if broken else None
    else:
        return None
    return next((found for where, item in items if (found := _locate(item, where))), None)
