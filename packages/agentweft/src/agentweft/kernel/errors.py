"""内核使用的错误与控制信号。"""

from collections.abc import Sequence

from pydantic import JsonValue

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from agentweft.storage.documents import displayable


class ConfigurationError(Exception):
    """应用声明或实例配置不完整。启动时抛出，列出全部问题。"""

    def __init__(self, problems: Sequence[str]) -> None:
        """汇总问题。

        Args:
            problems: 每个问题一行说明，指出具体位置。
        """
        super().__init__("\n".join(problems))
        self.problems = tuple(problems)


class MisuseError(AgentWeftError):
    """业务代码没有按约定使用框架。说明由框架写定，不含业务内容，因此可以原样返回给调用方。"""

    def __init__(self, message: str) -> None:
        """创建错误。

        Args:
            message: 哪里用错了，应当怎样写。
        """
        super().__init__(ErrorCode.INTERNAL, message, phase=Phase.RESULT)


class Parked(BaseException):
    """流程需要等待。由流程适配层抛出，Worker 收到后登记等待条件并释放执行权。

    继承 BaseException，避免被业务代码的 `except Exception` 误当成错误吞掉。

    Attributes:
        waits: 当前全部等待条件，格式与 `park_run` 的参数一致。
    """

    def __init__(self, waits: Sequence[dict[str, JsonValue]]) -> None:
        """记录等待条件。

        Args:
            waits: 当前全部等待条件。
        """
        super().__init__(f"{len(waits)} 个等待条件")
        self.waits = list(waits)


def denied(message: str) -> AgentWeftError:
    """创建无权限错误。

    Args:
        message: 说明，不含敏感信息。

    Returns:
        错误对象。
    """
    return AgentWeftError(ErrorCode.FORBIDDEN, message, phase=Phase.ADMISSION)


def disabled(message: str) -> AgentWeftError:
    """创建已停用错误。

    Args:
        message: 说明，不含敏感信息。

    Returns:
        错误对象。
    """
    return AgentWeftError(ErrorCode.DISABLED, message, phase=Phase.ADMISSION)


def describe(error: AgentWeftError) -> dict[str, JsonValue]:
    """转换成可以存储和返回给调用方的结构。

    Args:
        error: 框架错误。

    Returns:
        错误码、说明、阶段、是否可重试与上游状态码。
    """
    return {
        "code": error.code.value,
        "message": displayable(str(error)),
        "phase": error.phase.value,
        "retryable": error.retryable,
        "upstream_status": error.upstream_status,
    }


def not_found(what: str) -> AgentWeftError:
    """创建不存在错误。

    Args:
        what: 对象名称。

    Returns:
        错误对象。
    """
    return AgentWeftError(ErrorCode.NOT_FOUND, f"{what}不存在", phase=Phase.ADMISSION)
