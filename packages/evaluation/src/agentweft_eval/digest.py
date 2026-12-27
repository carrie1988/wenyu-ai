"""内容摘要。相同内容得到相同摘要，与字段顺序和书写格式无关。

改编自 Harnessix evalkit，来源见仓库根目录 PROVENANCE.md。
"""

import hashlib
import json

from pydantic import BaseModel, JsonValue


def bytes_digest(content: bytes) -> str:
    """计算一段字节的摘要。

    Args:
        content: 完整内容。

    Returns:
        `sha256:` 加 64 位十六进制数。
    """
    return "sha256:" + hashlib.sha256(content).hexdigest()


def content_digest(value: BaseModel | JsonValue) -> str:
    """计算结构化内容的摘要。先转换成键已排序、没有多余空白的 JSON。

    Args:
        value: 数据模型，或 JSON 值。

    Returns:
        摘要，格式同 `bytes_digest`。
    """
    data = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return bytes_digest(text.encode())
