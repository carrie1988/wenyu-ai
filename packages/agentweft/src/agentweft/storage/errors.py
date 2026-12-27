"""把数据库函数的错误码转换成框架错误。"""

import psycopg

from agentweft.contracts import AgentWeftError, ErrorCode, Phase

# 租约失效时数据库函数使用的错误码。
LEASE_LOST = "AW001"
# 其余自定义错误码与对外错误码、说明的对应关系。
_CODES = {
    "AW002": (ErrorCode.CONFLICT, "相同的键已用于不同内容"),
    "AW003": (ErrorCode.CONFLICT, "数据已被其他请求修改"),
    "AW004": (ErrorCode.OVERLOADED, "排队任务已达上限"),
    "AW005": (ErrorCode.DISABLED, "应用或动作已停用"),
    "AW006": (ErrorCode.CONFLICT, "审批已失效、内容已变化或不能由本人批准"),
}
# 排队已满时建议调用方等待的秒数。
_RETRY_AFTER_S = 5.0


class LeaseLostError(Exception):
    """当前执行者的租约已失效，必须立即停止，不得再写任何结果。"""


def translate(error: psycopg.Error) -> Exception:
    """转换数据库错误。

    Args:
        error: 数据库驱动抛出的错误。

    Returns:
        框架错误；不认识的错误原样返回。
    """
    if error.sqlstate == LEASE_LOST:
        return LeaseLostError("lease lost")
    if error.sqlstate not in _CODES:
        return error
    code, message = _CODES[error.sqlstate]
    overloaded = code is ErrorCode.OVERLOADED
    return AgentWeftError(
        code,
        message,
        phase=Phase.ADMISSION,
        retryable=overloaded,
        retry_after_s=_RETRY_AFTER_S if overloaded else None,
    )
