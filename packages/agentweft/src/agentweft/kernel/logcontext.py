"""日志上下文：为一次执行期间的全部日志附上编号，便于从日志找到任务。

改编自 Harnessix `observability/logging.py`，来源记录见仓库根目录的 PROVENANCE.md。
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType

# 允许写入日志的字段。其余字段被忽略，误传的凭据或正文不会进入日志。
ALLOWED_FIELDS = frozenset({"tenant_id", "instance_id", "run_id", "action_id"})
# 当前上下文绑定的字段，随异步任务传播。
_fields: ContextVar[Mapping[str, str]] = ContextVar(
    "agentweft_log_fields", default=MappingProxyType({})
)


@contextmanager
def bind_log_context(**values: object) -> Iterator[None]:
    """绑定日志字段，退出时恢复。嵌套使用时内层补充外层。

    Args:
        values: 字段；不在允许范围内或值为 None 的被忽略。

    Yields:
        绑定生效期间。
    """
    added = {
        name: str(value)
        for name, value in values.items()
        if name in ALLOWED_FIELDS and value is not None
    }
    token = _fields.set({**_fields.get(), **added})
    try:
        yield
    finally:
        _fields.reset(token)


def log_fields() -> Mapping[str, str]:
    """返回当前绑定的日志字段。

    Returns:
        字段名到值。
    """
    return _fields.get()
