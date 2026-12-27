"""写动作账本与审批的存取。状态变化与审计在同一事务内由数据库函数完成。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from psycopg.types.json import Jsonb
from pydantic import JsonValue

from agentweft.contracts import ActionState, ActionTicket, Principal
from agentweft.storage.database import Database
from agentweft.storage.runs import Lease


@dataclass(frozen=True, slots=True, kw_only=True)
class Proposal:
    """登记一个写动作所需的数据。

    Attributes:
        lease: 所属任务的执行权；由工具网关发起时为 None。
        principal: 发起人。
        instance_id: 应用实例编号。
        operation: 写动作名称。
        environment: 目标环境。
        business_key: 业务键。
        params: 已校验的参数。
        digest: 参数摘要。
        resource_version: 资源版本；不涉及并发修改时为 None。
        approval: 审批要求；None 表示免审批。
        trace_parent: 当前链路标识；没有为 None。
    """

    lease: Lease | None
    principal: Principal
    instance_id: str
    operation: str
    environment: str
    business_key: str
    params: JsonValue
    digest: str
    resource_version: str | None
    approval: Mapping[str, JsonValue] | None
    trace_parent: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ActionRecord:
    """一个写动作的内容。

    Attributes:
        action_id: 动作编号。
        run_id: 所属任务；由工具网关发起时为 None。
        instance_id: 应用实例编号。
        principal: 发起人。
        proposers: 提出过同一意图的全部用户，包含发起人。
        operation: 写动作名称。
        business_key: 业务键。
        params: 参数。
        state: 当前状态。
        attempts: 已提交次数。
        receipt: 下游回执；未成功时为 None。
        error: 最近一次错误；没有时为 None。
        trace_parent: 发起方的链路标识；没有为 None。
    """

    action_id: UUID
    run_id: UUID | None
    instance_id: str
    principal: Principal
    proposers: frozenset[str]
    operation: str
    business_key: str
    params: JsonValue
    state: ActionState
    attempts: int
    receipt: JsonValue
    error: JsonValue
    trace_parent: str | None


type Outcome = Literal["succeeded", "failed", "unknown", "manual", "resubmit", "deferred"]
type ClaimMode = Literal["dispatch", "reconcile"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Settlement:
    """执行或对账的结论。

    Attributes:
        outcome: `succeeded`、`failed`、`unknown`、`manual`、`resubmit`（对账确认未生效）
            或 `deferred`（请求没有发出）。
        receipt: 成功时的回执。
        error: 失败或结果不明的原因。
        delay_s: 多久之后可以再次领取，单位秒。
    """

    outcome: Outcome
    receipt: JsonValue = None
    error: Mapping[str, JsonValue] | None = None
    delay_s: float = 0.0


class ActionStore:
    """动作的登记、领取与结算。

    Attributes:
        database: 所在数据库。
    """

    def __init__(self, database: Database) -> None:
        """绑定数据库。

        Args:
            database: 所在数据库。
        """
        self.database = database

    async def propose(self, new: Proposal) -> ActionTicket:
        """登记写入意图。同一业务意图返回已有的动作。

        Args:
            new: 提案内容。

        Returns:
            提案凭证。
        """
        run = (new.lease.target_id, new.lease.epoch) if new.lease else (None, None)
        rows = await self.database.call(
            "SELECT * FROM agentweft.propose_action"
            "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            *(new.principal.tenant_id, *run, new.instance_id, new.principal.subject_id),
            *(new.principal.auth_ref, new.operation, new.environment, new.business_key),
            *(Jsonb(new.params), new.digest, new.resource_version),
            *(Jsonb(new.approval) if new.approval else None, new.trace_parent),
        )
        return ActionTicket(rows[0]["action_id"], ActionState(rows[0]["state"]), rows[0]["created"])

    async def get(self, tenant_id: str, action_id: UUID) -> ActionRecord | None:
        """读取动作。

        Args:
            tenant_id: 租户编号。
            action_id: 动作编号。

        Returns:
            动作内容；不存在时为 None。
        """
        rows = await self.database.read(
            tenant_id,
            "SELECT action_id, run_id, instance_id, subject_id, auth_ref, operation, "
            "business_key, params, state, attempts, receipt, error, trace_parent, "
            "ARRAY(SELECT e.actor FROM action_events e WHERE e.tenant_id = a.tenant_id "
            "AND e.action_id = a.action_id AND e.kind IN ('proposed', 'joined')) AS proposers "
            "FROM actions a WHERE tenant_id = %s AND action_id = %s",
            *(tenant_id, action_id),
        )
        if not rows:
            return None
        row = rows[0]
        principal = Principal(tenant_id, row.pop("subject_id"), row.pop("auth_ref"))
        proposers, state = frozenset(row.pop("proposers")), ActionState(row.pop("state"))
        return ActionRecord(principal=principal, proposers=proposers, state=state, **row)

    async def claim(
        self,
        claim: str,
        repeated: bool,
        mode: ClaimMode,
        operations: Sequence[str],
        environment: str,
        lease_s: float,
    ) -> Lease | None:
        """领取一个动作。

        Args:
            claim: 领取编号，以执行者名称开头。
            repeated: 是否沿用上一次的编号，取回没有收到应答的领取。
            mode: `dispatch` 提交，`reconcile` 对账。
            operations: 本进程能处理的写动作。
            environment: 目标环境。
            lease_s: 租约时长，单位秒。

        Returns:
            执行权；没有可领取的动作时为 None。
        """
        rows = await self.database.call(
            "SELECT * FROM agentweft.claim_action(%s, %s, %s, %s, make_interval(secs => %s), %s)",
            *(claim, mode, list(operations), environment, lease_s, repeated),
        )
        if not rows:
            return None
        return Lease(rows[0]["tenant_id"], rows[0]["action_id"], rows[0]["lease_epoch"])

    async def settle(self, lease: Lease, executor: str, result: Settlement) -> bool:
        """写回结论。

        Args:
            lease: 执行权。
            executor: 执行者名称。
            result: 结论。

        Returns:
            结论是否被采用；执行权已过期时为 False，内容只作为证据保留。
        """
        rows = await self.database.call(
            "SELECT agentweft.settle_action"
            "(%s, %s, %s, %s, %s, %s, %s, make_interval(secs => %s)) AS accepted",
            *(lease.tenant_id, lease.target_id, lease.epoch, executor, result.outcome),
            *(Jsonb(result.receipt) if result.receipt is not None else None,),
            *(Jsonb(result.error) if result.error else None, result.delay_s),
        )
        return bool(rows[0]["accepted"])

    async def history(self, tenant_id: str, action_id: UUID) -> list[dict[str, Any]]:
        """读取动作的审计记录。

        Args:
            tenant_id: 租户编号。
            action_id: 动作编号。

        Returns:
            按发生顺序排列的记录，包含类型、操作者、细节与时刻。
        """
        return await self.database.read(
            tenant_id,
            "SELECT kind, actor, detail, created_at FROM action_events "
            "WHERE tenant_id = %s AND action_id = %s ORDER BY event_id",
            *(tenant_id, action_id),
        )

    async def unknown_for_s(self, tenant_id: str, action_id: UUID) -> float:
        """查询最近一次提交的结果不明已持续多久，用于判断是否已超过下游的生效期限。

        从第一次记为结果不明算起，它一定不早于请求发出；从领取算起则可能早很多，造成过早重发。
        由数据库计算：各执行器的本机时钟可能有偏差。

        Args:
            tenant_id: 租户编号。
            action_id: 结果不明的动作。

        Returns:
            秒数。
        """
        rows = await self.database.read(
            tenant_id,
            "SELECT extract(epoch FROM clock_timestamp() - min(created_at)) AS seconds "
            "FROM action_events WHERE tenant_id = %s AND action_id = %s AND kind = 'unknown' "
            "AND event_id > (SELECT max(event_id) FROM action_events "
            "WHERE tenant_id = %s AND action_id = %s AND kind = 'dispatch')",
            *(tenant_id, action_id, tenant_id, action_id),
        )
        return float(rows[0]["seconds"])

    async def sweep(self) -> int:
        """处理过期审批与失联的执行者。

        Returns:
            处理的数量。
        """
        rows = await self.database.call("SELECT agentweft.sweep_actions(100) AS swept")
        return int(rows[0]["swept"])

    async def resolve(
        self, principal: Principal, action_id: UUID, receipt: JsonValue, evidence: str
    ) -> None:
        """人工处理无法自动判断的动作。

        Args:
            principal: 处理人。
            action_id: 动作编号。
            receipt: 确认已生效时的回执；None 表示确认未生效。
            evidence: 判断依据。
        """
        await self.database.call(
            "SELECT agentweft.resolve_manual(%s, %s, %s, %s, %s, %s)",
            *(principal.tenant_id, action_id, principal.subject_id, receipt is not None),
            *(Jsonb(receipt) if receipt is not None else None, evidence),
        )


class ApprovalStore:
    """审批的查询与决定。

    Attributes:
        database: 使用接口角色的数据库。
    """

    def __init__(self, database: Database) -> None:
        """绑定数据库。

        Args:
            database: 使用接口角色的数据库。
        """
        self.database = database

    async def pending(
        self, tenant_id: str, roles: Sequence[str], limit: int = 100
    ) -> list[dict[str, Any]]:
        """列出等待指定角色处理的审批。

        Args:
            tenant_id: 租户编号。
            roles: 审批角色。
            limit: 最多返回的数量。

        Returns:
            审批内容，包含动作参数与摘要，按到期时间排序。
        """
        return await self.database.read(
            tenant_id,
            "SELECT p.approval_id, p.role, p.params_digest, p.expires_at, a.action_id, "
            "a.operation, a.params, a.subject_id AS proposed_by FROM approvals p "
            "JOIN actions a USING (tenant_id, action_id) WHERE p.tenant_id = %s "
            "AND p.state = 'pending' AND p.role = ANY (%s) ORDER BY p.expires_at LIMIT %s",
            *(tenant_id, list(roles), limit),
        )

    async def role(self, tenant_id: str, approval_id: UUID) -> str | None:
        """查询审批要求的角色。

        Args:
            tenant_id: 租户编号。
            approval_id: 审批编号。

        Returns:
            角色名；审批不存在时为 None。
        """
        rows = await self.database.read(
            tenant_id,
            "SELECT role FROM approvals WHERE tenant_id = %s AND approval_id = %s",
            *(tenant_id, approval_id),
        )
        return str(rows[0]["role"]) if rows else None

    async def decide(
        self, principal: Principal, approval_id: UUID, approve: bool, digest: str
    ) -> None:
        """提交审批决定。

        Args:
            principal: 审批人，角色已由调用方核对。
            approval_id: 审批编号。
            approve: 是否批准。
            digest: 审批人看到的参数摘要。
        """
        await self.database.call(
            "SELECT agentweft.decide_approval(%s, %s, %s, %s, %s)",
            *(principal.tenant_id, approval_id, principal.subject_id, approve, digest),
        )
