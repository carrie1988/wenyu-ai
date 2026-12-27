"""写动作契约。应用只能提交提案，真正写入由动作执行器通过连接器完成。"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel

from agentweft.contracts.context import CallContext


# 动作状态，与数据库 `agentweft.actions.state` 一一对应。
class ActionState(StrEnum):
    # 等待审批。
    PENDING_APPROVAL = "pending_approval"
    # 已获准，等待执行器领取。
    APPROVED = "approved"
    # 执行器已领取，请求可能已经发出。
    DISPATCHING = "dispatching"
    # 结果不明，等待对账。
    UNKNOWN = "unknown"
    # 已取得回执。
    SUCCEEDED = "succeeded"
    # 下游明确拒绝，未生效。
    FAILED = "failed"
    # 无法自动判断，等待人工处理。
    MANUAL = "manual"
    # 审批人拒绝。
    REJECTED = "rejected"
    # 审批超时。
    EXPIRED = "expired"
    # 执行前被取消。
    CANCELLED = "cancelled"


# 谁来批准写入。
class ApprovalMode(StrEnum):
    # 不需要额外批准，仍会校验权限并记录审计。
    NONE = "none"
    # 由指定角色批准。
    ROLE = "role"


@dataclass(frozen=True, slots=True)
class ApprovalPolicy:
    """动作的默认审批要求。应用实例的配置只能收紧，不能放宽。

    Attributes:
        mode: 审批方式。
        role: 审批角色；`mode` 为 ROLE 时必填。
        ttl_s: 等待审批的最长时间，单位秒。
        allow_self: 发起人能否批准自己的提案。
    """

    mode: ApprovalMode
    role: str | None = None
    ttl_s: int = 3600
    allow_self: bool = False

    def __post_init__(self) -> None:
        """检查审批角色。

        Raises:
            ValueError: 需要角色批准却没有填写角色，这样的动作永远无法批准。
        """
        if self.mode is ApprovalMode.ROLE and not self.role:
            raise ValueError("ApprovalMode.ROLE 必须同时填写 role")


@dataclass(frozen=True, slots=True, kw_only=True)
class Action[In: BaseModel, Receipt: BaseModel]:
    """一种外部写入意图。应用声明它，平台绑定连接器。

    Attributes:
        name: 带版本的唯一名称，例如 `order.create.v1`。
        permission: 发起人必须具有的平台权限，执行前会再次检查。
        input: 参数模型；批准后参数不可修改。
        receipt: 下游回执模型，后续步骤只能使用它。
        business_key: 从参数得出业务键。同一业务意图必须得到同一个键，不得包含时间或随机数。
        approval: 默认审批要求。
        resource_version: 读取参数中携带的资源版本；None 表示不涉及并发修改。
        description: 给模型看的用途说明；交给 Agent 的写动作必须填写。
    """

    name: str
    permission: str
    input: type[In]
    receipt: type[Receipt]
    business_key: Callable[[In], str]
    approval: ApprovalPolicy
    resource_version: Callable[[In], str] | None = None
    description: str = ""


# 请求结果不明时的恢复手段。
class Recovery(StrEnum):
    # 下游认幂等键，可用同一个键安全重发。
    IDEMPOTENT_KEY = "idempotent_key"
    # 下游可按业务键查询结果，先查再决定是否重发。
    LOOKUP = "lookup"
    # 两者都不支持，只能转人工。
    MANUAL = "manual"


@dataclass(frozen=True, slots=True)
class ConnectorCapability:
    """连接器声明的下游能力。声明必须有联调证据，才能连接生产环境。

    Attributes:
        recovery: 结果不明时的恢复手段。
        settle_s: 请求发出后下游最迟多久会生效，单位秒；此前查不到结果不能判定为未生效。
        timeout_s: 单次提交或查询的时限，单位秒。
        evidence_ref: 真实环境一致性测试报告的引用；None 时只能连接模拟器或测试环境。
    """

    recovery: Recovery
    settle_s: float
    timeout_s: float = 30.0
    evidence_ref: str | None = None


@dataclass(frozen=True, slots=True)
class LookupResult[Receipt: BaseModel]:
    """按业务键查询的结果。

    Attributes:
        receipt: 已生效时的回执；没有查到为 None。
        conclusive: 没有查到时，是否能确定没有生效。
    """

    receipt: Receipt | None
    conclusive: bool


class ActionConnector[In: BaseModel, Receipt: BaseModel](Protocol):
    """写动作的下游实现。只在动作执行器进程中加载，写凭据也只在那里可用。

    Attributes:
        capability: 下游恢复能力。
    """

    capability: ConnectorCapability

    async def submit(self, ctx: CallContext, idempotency_key: str, data: In) -> Receipt:
        """提交一次写入，不得在内部自动重试。

        Args:
            ctx: 重新鉴权后的可信上下文。
            idempotency_key: 由动作编号得出的稳定键，重发时保持不变。
            data: 已批准的参数。

        Returns:
            下游回执。

        Raises:
            Rejected: 下游明确拒绝且未生效。其他任何异常都会按结果不明处理。
        """
        ...

    async def lookup(
        self, ctx: CallContext, idempotency_key: str, data: In
    ) -> LookupResult[Receipt]:
        """查询之前的提交是否已经生效。

        Args:
            ctx: 可信上下文。
            idempotency_key: 与提交时相同的键。
            data: 已批准的参数，供只能按业务字段查询的下游使用。

        Returns:
            查询结果；下游不支持查询时返回不确定。
        """
        ...


@dataclass(frozen=True, slots=True)
class ActionTicket:
    """提案凭证。拿到它只表示已经登记，不表示已经执行。

    Attributes:
        action_id: 动作编号。
        state: 登记后的当前状态。
        created: 是否由本次调用新建；False 表示同一业务意图已经存在。
    """

    action_id: UUID
    state: ActionState
    created: bool
