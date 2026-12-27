"""把数据库错误转换成框架错误。存储层之外不需要认识数据库驱动的异常。"""

import psycopg
from psycopg import errors

from agentweft.contracts import AgentWeftError, ErrorCode, Phase

# 租约失效时数据库函数使用的错误码。
LEASE_LOST = "AW001"
# 内容超过数据库限制的错误类别。驱动把它归为运行故障，但重试不会成功。
_LIMIT_EXCEEDED = "54"
# 其余自定义错误码与对外错误码、说明的对应关系。`{}` 处填入数据库函数给出的内容。
_CODES = {
    "AW002": (ErrorCode.CONFLICT, "相同的请求键已用于不同的输入"),
    "AW003": (ErrorCode.CONFLICT, "数据已被其他请求修改"),
    "AW004": (ErrorCode.OVERLOADED, "排队任务已达上限"),
    "AW005": (ErrorCode.DISABLED, "应用或动作已停用"),
    "AW006": (ErrorCode.CONFLICT, "审批已经结束：已有决定、已过期或已取消"),
    "AW007": (ErrorCode.CANCELLED, "任务已请求取消，不能再登记写动作"),
    "AW008": (ErrorCode.CONFLICT, "写动作的内容与审批时看到的不同，请重新查看"),
    "AW009": (ErrorCode.FORBIDDEN, "不能审批自己提出的写动作"),
    "AW010": (ErrorCode.CONFLICT, "写动作 {} 的相同业务键已有参数不同的申请"),
    errors.ForeignKeyViolation.sqlstate: (ErrorCode.NOT_FOUND, "引用的对象不存在"),
    errors.CheckViolation.sqlstate: (ErrorCode.INVALID_INPUT, "内容超出允许的范围"),
}
# 排队已满时建议调用方等待的秒数。
_RETRY_AFTER_S = 5.0


class LeaseLostError(Exception):
    """当前执行者的租约已失效，必须立即停止，不得再写任何结果。"""


class DatabaseUnavailableError(AgentWeftError):
    """数据库暂时不可用：连接中断、正在重启、切换到只读节点，或没有在时限内响应。

    语句可能已经生效，只有带代次或唯一键保护的写入才能直接重试。
    """

    def __init__(self) -> None:
        """创建错误。说明固定，原始错误保存在 `__cause__` 中。"""
        super().__init__(
            ErrorCode.UPSTREAM_UNAVAILABLE,
            "数据库暂时不可用",
            phase=Phase.UPSTREAM,
            retryable=True,
        )


def translate(error: psycopg.Error) -> Exception | None:
    """转换数据库错误。

    Args:
        error: 数据库驱动抛出的错误。

    Returns:
        框架错误；不认识的错误说明代码有问题，返回 None。
    """
    if (error.sqlstate or "").startswith(_LIMIT_EXCEEDED):
        message = "内容过大，超过数据库的限制，例如业务键或请求键过长"
        return AgentWeftError(ErrorCode.INVALID_INPUT, message, phase=Phase.ADMISSION)
    if isinstance(error, psycopg.OperationalError | errors.ReadOnlySqlTransaction):
        return DatabaseUnavailableError()
    if error.sqlstate == LEASE_LOST:
        return LeaseLostError("lease lost")
    if isinstance(error, psycopg.DataError):
        message = "内容含有数据库不能保存的字符或数值"
        return AgentWeftError(ErrorCode.INVALID_INPUT, message, phase=Phase.ADMISSION)
    if error.sqlstate not in _CODES:
        return None
    code, message = _CODES[error.sqlstate]
    overloaded = code is ErrorCode.OVERLOADED
    return AgentWeftError(
        code,
        message.format(error.diag.message_primary),
        phase=Phase.ADMISSION,
        retryable=overloaded,
        retry_after_s=_RETRY_AFTER_S if overloaded else None,
    )
