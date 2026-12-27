"""可信调用上下文。只能由平台根据网关凭据构造，业务输入和模型输出都不能影响它。"""

import time
from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class Principal:
    """经过认证的调用主体。由身份适配器创建，跨线程只读共享。

    Attributes:
        tenant_id: 租户编号，决定数据与配额的隔离范围。
        subject_id: 用户或服务主体编号，由身份源与主体标识组合得到，不使用邮箱或手机号。
        auth_ref: 登录会话或用户断言的引用。恢复长任务时用它重新查询权限，本身不是令牌。
    """

    tenant_id: str
    subject_id: str
    auth_ref: str


@dataclass(frozen=True, slots=True)
class CallContext:
    """单次工具或写动作执行的上下文。平台在每次调用前新建，不写入检查点。

    Attributes:
        principal: 本次调用代表的主体。
        instance_id: 应用实例编号，决定使用哪一套下游绑定与模型。
        node: 发起调用的节点名，用于授权收窄与追踪。
        run_id: 持久任务编号；短请求没有任务记录，为 None。
        trace_parent: W3C traceparent，需要作为同名请求头透传给下游；没有链路时为 None。
        deadline_monotonic_s: 截止时刻，取值来自 `time.monotonic()`，单位秒。
    """

    principal: Principal
    instance_id: str
    node: str
    run_id: UUID | None
    trace_parent: str | None
    deadline_monotonic_s: float

    def remaining_s(self) -> float:
        """计算距离截止时刻的剩余时间，供下游客户端设置超时。

        Returns:
            剩余秒数；已经超时返回 0，不返回负数。
        """
        return max(0.0, self.deadline_monotonic_s - time.monotonic())
