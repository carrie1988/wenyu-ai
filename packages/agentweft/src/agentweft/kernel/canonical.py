"""内容摘要。请求键与业务键的冲突判断、审批绑定都依赖它。"""

import hashlib
import json

from pydantic import BaseModel, JsonValue


def to_json(value: BaseModel) -> JsonValue:
    """把模型转换成可以存入数据库的 JSON 值。

    Args:
        value: 已校验的模型。

    Returns:
        JSON 值，字段名使用别名。
    """
    dumped: JsonValue = value.model_dump(mode="json", by_alias=True)
    return dumped


def digest(value: JsonValue) -> str:
    """计算内容摘要。键的先后顺序不影响结果。

    Args:
        value: JSON 值。

    Returns:
        十六进制 SHA-256。
    """
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()
