"""统一错误。保留上游状态与失败阶段，旧协议适配器据此还原原有状态码。"""

from enum import StrEnum


# 对外稳定的错误码，写入任务记录、事件与 HTTP 响应。新增允许，改名或删除属于破坏性变更。
class ErrorCode(StrEnum):
    # 输入不符合契约。
    INVALID_INPUT = "invalid_input"
    # 没有可信身份。
    UNAUTHENTICATED = "unauthenticated"
    # 身份有效但无权执行。
    FORBIDDEN = "forbidden"
    # 目标不存在，或对当前主体不可见。
    NOT_FOUND = "not_found"
    # 同一请求键或业务键携带了不同内容，或版本已变化。
    CONFLICT = "conflict"
    # 平台并发或排队达到上限。
    OVERLOADED = "overloaded"
    # 单次任务的调用、令牌或时长预算用尽。
    BUDGET_EXHAUSTED = "budget_exhausted"
    # 应用、工具、动作或 Skill 已被停用。
    DISABLED = "disabled"
    # 业务明确不支持的组合，例如未实现的数据库方言。
    UNSUPPORTED = "unsupported"
    # 上游拒绝了请求内容（4xx，不含 429）。
    UPSTREAM_REJECTED = "upstream_rejected"
    # 上游限流（429）。
    UPSTREAM_THROTTLED = "upstream_throttled"
    # 上游不可用（5xx，不含 504）或连接失败。
    UPSTREAM_UNAVAILABLE = "upstream_unavailable"
    # 上游超时（504）或在时限内没有响应。
    UPSTREAM_TIMEOUT = "upstream_timeout"
    # 上游返回内容不符合契约。
    UPSTREAM_INVALID = "upstream_invalid"
    # 平台总时限已到。
    DEADLINE_EXCEEDED = "deadline_exceeded"
    # 任务被取消。
    CANCELLED = "cancelled"
    # 执行者租约已失效，只在平台内部使用，不返回给调用方。
    LEASE_LOST = "lease_lost"
    # 未分类的平台内部错误。
    INTERNAL = "internal"


# 失败发生的阶段。区分“请求没有发出”与“发出后结果不明”，决定能否安全重试。
class Phase(StrEnum):
    # 受理与授权阶段，下游尚未收到请求。
    ADMISSION = "admission"
    # 已经或可能已经发给下游。
    UPSTREAM = "upstream"
    # 下游已返回全部或部分内容，之后传输、校验或保存时失败。
    RESULT = "result"


class AgentWeftError(Exception):
    """框架对外的唯一错误类型，由适配层或内核抛出。

    Attributes:
        code: 稳定错误码。
        phase: 失败阶段。
        retryable: 调用方原样重试是否可能成功；写动作不能只凭此值重试。
        upstream_status: 上游 HTTP 状态码；没有收到响应时为 None。
        retry_after_s: 建议等待秒数；上游或平台未给出时为 None。
    """

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        phase: Phase,
        retryable: bool = False,
        upstream_status: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        """创建错误。

        Args:
            code: 稳定错误码。
            message: 给运维看的说明，不得包含令牌、提示词或业务正文。
            phase: 失败阶段。
            retryable: 原样重试是否可能成功，默认不可重试。
            upstream_status: 上游 HTTP 状态码，没有则为 None。
            retry_after_s: 建议等待秒数，没有则为 None。
        """
        super().__init__(message)
        self.code = code
        self.phase = phase
        self.retryable = retryable
        self.upstream_status = upstream_status
        self.retry_after_s = retry_after_s


class Rejected(AgentWeftError):
    """下游明确拒绝写入，且保证没有产生业务效果。

    写动作连接器只有在能确定“未生效”时才可抛出它；其他异常一律按结果不明处理。
    """

    def __init__(self, message: str, *, upstream_status: int | None = None) -> None:
        """创建明确拒绝。

        Args:
            message: 拒绝原因，不含敏感正文。
            upstream_status: 上游 HTTP 状态码，没有则为 None。
        """
        super().__init__(
            ErrorCode.UPSTREAM_REJECTED,
            message,
            phase=Phase.UPSTREAM,
            upstream_status=upstream_status,
        )
