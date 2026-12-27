"""持久任务的存取。写入全部通过数据库函数完成，函数内部核对租约。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from psycopg.types.json import Jsonb
from pydantic import JsonValue

from agentweft.contracts import Principal, RunEvent, RunTicket
from agentweft.storage.database import Database

# 任务的终态。
type FinalState = Literal["succeeded", "failed", "cancelled"]


@dataclass(frozen=True, slots=True)
class Lease:
    """一次领取得到的执行权。代次变化后，持有旧代次的执行者不能再写入。

    Attributes:
        tenant_id: 租户编号。
        target_id: 被领取的任务或写动作的编号。
        epoch: 租约代次。
    """

    tenant_id: str
    target_id: UUID
    epoch: int


@dataclass(frozen=True, slots=True)
class RunRecord:
    """执行任务所需的数据。

    Attributes:
        principal: 发起任务的主体。
        instance_id: 应用实例编号。
        payload: 任务输入。
        carried: 内核上次执行留下的数据。
        trace_parent: 受理时的链路标识；没有为 None。
    """

    principal: Principal
    instance_id: str
    payload: JsonValue
    carried: dict[str, Any]
    trace_parent: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class NewRun:
    """受理一个任务所需的数据。

    Attributes:
        instance_id: 应用实例编号。
        principal: 发起人。
        request_key: 请求键。
        payload: 已校验的输入。
        digest: 输入摘要。
        parent_run_id: 启动它的任务；由短请求或接口启动时为 None。
        trace_parent: 当前链路标识；没有为 None。
    """

    instance_id: str
    principal: Principal
    request_key: str
    payload: JsonValue
    digest: str
    parent_run_id: UUID | None = None
    trace_parent: str | None = None


class RunStore:
    """任务、事件与等待条件。

    Attributes:
        database: 所在数据库。
    """

    def __init__(self, database: Database) -> None:
        """绑定数据库。

        Args:
            database: 所在数据库。
        """
        self.database = database

    async def accept(self, new: NewRun) -> RunTicket:
        """受理任务。相同请求键返回原任务。

        Args:
            new: 任务数据。

        Returns:
            任务凭证。
        """
        rows = await self.database.call(
            "SELECT * FROM agentweft.accept_run(%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            *(new.principal.tenant_id, new.instance_id, new.principal.subject_id),
            *(new.principal.auth_ref, new.request_key, Jsonb(new.payload), new.digest),
            *(new.parent_run_id, new.trace_parent),
        )
        return RunTicket(rows[0]["run_id"], rows[0]["created"])

    async def claim(
        self, claim: str, repeated: bool, releases: Sequence[str], lease_s: float
    ) -> Lease | None:
        """领取一个任务。

        Args:
            claim: 领取编号，以执行者名称开头。
            repeated: 是否沿用上一次的编号，取回没有收到应答的领取。
            releases: 本进程能执行的发布版本。
            lease_s: 租约时长，单位秒。

        Returns:
            执行权；没有可领取的任务时为 None。
        """
        rows = await self.database.call(
            "SELECT * FROM agentweft.claim_run(%s, %s, make_interval(secs => %s), %s)",
            *(claim, list(releases), lease_s, repeated),
        )
        if not rows:
            return None
        return Lease(rows[0]["tenant_id"], rows[0]["run_id"], rows[0]["lease_epoch"])

    async def load(self, lease: Lease) -> RunRecord:
        """读取刚领取的任务。

        Args:
            lease: 执行权。

        Returns:
            任务数据。
        """
        row = (
            await self.database.call(
                "SELECT subject_id, auth_ref, instance_id, input, carried, trace_parent "
                "FROM agentweft.runs WHERE tenant_id = %s AND run_id = %s",
                *(lease.tenant_id, lease.target_id),
            )
        )[0]
        principal = Principal(lease.tenant_id, row["subject_id"], row["auth_ref"])
        return RunRecord(
            principal, row["instance_id"], row["input"], row["carried"], row["trace_parent"]
        )

    async def renew(self, lease: Lease, lease_s: float, carried: Mapping[str, Any]) -> bool:
        """续租并保存内核数据。

        Args:
            lease: 执行权。
            lease_s: 新的租约时长，单位秒。
            carried: 内核数据。

        Returns:
            用户是否已请求取消。
        """
        rows = await self.database.call(
            "SELECT agentweft.renew_run(%s, %s, %s, make_interval(secs => %s), %s) AS cancelled",
            *(lease.tenant_id, lease.target_id, lease.epoch, lease_s, Jsonb(carried)),
        )
        return bool(rows[0]["cancelled"])

    async def append(
        self, lease: Lease, batch: UUID, events: Sequence[Mapping[str, JsonValue]]
    ) -> None:
        """追加一批事件。

        Args:
            lease: 执行权。
            batch: 批次编号。没有收到应答时用原编号重发，已经写入的不会重复。
            events: 事件列表，每项包含 `kind` 与 `payload`。
        """
        await self.database.call(
            "SELECT agentweft.append_events(%s, %s, %s, %s, %s)",
            *(lease.tenant_id, lease.target_id, lease.epoch, batch, Jsonb(list(events))),
        )

    async def park(
        self, lease: Lease, waits: Sequence[Mapping[str, JsonValue]], carried: Mapping[str, Any]
    ) -> None:
        """进入等待并释放执行权。

        Args:
            lease: 执行权。
            waits: 当前全部等待条件。
            carried: 内核数据。
        """
        await self.database.call(
            "SELECT agentweft.park_run(%s, %s, %s, %s, %s)",
            *(lease.tenant_id, lease.target_id, lease.epoch, Jsonb(list(waits)), Jsonb(carried)),
        )

    async def requeue(self, lease: Lease, delay_s: float, carried: Mapping[str, Any]) -> None:
        """放弃本次执行，延迟后重新排队。

        Args:
            lease: 执行权。
            delay_s: 延迟，单位秒。
            carried: 内核数据。
        """
        await self.database.call(
            "SELECT agentweft.requeue_run(%s, %s, %s, make_interval(secs => %s), %s)",
            *(lease.tenant_id, lease.target_id, lease.epoch, delay_s, Jsonb(carried)),
        )

    async def finish(
        self,
        lease: Lease,
        state: FinalState,
        output: JsonValue,
        error: Mapping[str, JsonValue] | None,
        carried: Mapping[str, Any],
    ) -> None:
        """写入终态。

        Args:
            lease: 执行权。
            state: 终态。
            output: 成功时的结果。
            error: 失败时的错误。
            carried: 内核数据，保留作为用量记录。
        """
        await self.database.call(
            "SELECT agentweft.finish_run(%s, %s, %s, %s, %s, %s, %s)",
            *(lease.tenant_id, lease.target_id, lease.epoch, state),
            *(Jsonb(output) if state == "succeeded" else None, Jsonb(error) if error else None),
            Jsonb(carried),
        )

    async def answers(self, lease: Lease) -> dict[str, JsonValue]:
        """读取已满足的等待条件。

        Args:
            lease: 执行权。

        Returns:
            等待编号到恢复值的映射。
        """
        rows = await self.database.call(
            "SELECT wait_id, value FROM agentweft.run_waits "
            "WHERE tenant_id = %s AND run_id = %s AND resolved_at IS NOT NULL",
            *(lease.tenant_id, lease.target_id),
        )
        return {row["wait_id"]: row["value"] for row in rows}

    async def wake_timers(self) -> int:
        """唤醒定时器到期的任务。

        Returns:
            唤醒的数量。
        """
        rows = await self.database.call("SELECT agentweft.wake_due_timers(100) AS woken")
        return int(rows[0]["woken"])


@dataclass(frozen=True, slots=True, kw_only=True)
class RunView:
    """任务的对外视图。

    Attributes:
        run_id: 任务编号。
        instance_id: 应用实例编号。
        subject_id: 发起人。
        release_id: 执行它的发布版本。
        state: 任务状态。
        trace_parent: 链路标识；没有为 None。
        usage: 累计用量。
        output: 成功时的结果。
        error: 失败时的错误。
        waits: 尚未满足的等待条件。
        created_at: 受理时刻。
        finished_at: 结束时刻；未结束为 None。
    """

    run_id: UUID
    instance_id: str
    subject_id: str
    release_id: str
    state: str
    trace_parent: str | None
    usage: JsonValue
    output: JsonValue
    error: JsonValue
    waits: list[dict[str, Any]]
    created_at: datetime
    finished_at: datetime | None


class RunViews:
    """面向调用方的任务查询与操作，限定在一个租户范围内。

    Attributes:
        database: 使用接口角色的数据库。
    """

    def __init__(self, database: Database) -> None:
        """绑定数据库。

        Args:
            database: 使用接口角色的数据库。
        """
        self.database = database

    async def get(self, tenant_id: str, run_id: UUID) -> RunView | None:
        """查询任务。

        Args:
            tenant_id: 租户编号。
            run_id: 任务编号。

        Returns:
            任务视图；不存在时为 None。
        """
        async with self.database.tenant(tenant_id) as conn:
            cursor = await conn.execute(
                "SELECT run_id, instance_id, subject_id, release_id, state, trace_parent, "
                "carried -> 'usage' AS usage, output, error, created_at, finished_at "
                "FROM runs WHERE tenant_id = %s AND run_id = %s",
                (tenant_id, run_id),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            waits = await conn.execute(
                "SELECT w.wait_id, w.kind, w.action_id, a.state AS action_state, w.due_at, "
                "w.detail FROM run_waits w LEFT JOIN actions a USING (tenant_id, action_id) "
                "WHERE w.tenant_id = %s AND w.run_id = %s AND w.resolved_at IS NULL",
                (tenant_id, run_id),
            )
            return RunView(**row, waits=await waits.fetchall())

    async def events(
        self, tenant_id: str, run_id: UUID, after: int, limit: int = 200
    ) -> list[RunEvent]:
        """按序号读取事件。

        Args:
            tenant_id: 租户编号。
            run_id: 任务编号。
            after: 从哪个序号之后开始。
            limit: 最多返回的数量。

        Returns:
            序号递增的事件。
        """
        rows = await self.database.read(
            tenant_id,
            "SELECT run_id, seq, kind, payload, created_at FROM run_events "
            "WHERE tenant_id = %s AND run_id = %s AND seq > %s ORDER BY seq LIMIT %s",
            *(tenant_id, run_id, after, limit),
        )
        return [RunEvent(**row) for row in rows]

    async def cancel(self, principal: Principal, run_id: UUID) -> str:
        """请求取消任务。

        Args:
            principal: 操作人。
            run_id: 任务编号。

        Returns:
            任务的当前状态。
        """
        rows = await self.database.call(
            "SELECT agentweft.cancel_run(%s, %s, %s) AS state",
            *(principal.tenant_id, run_id, principal.subject_id),
        )
        return str(rows[0]["state"])

    async def answer(self, tenant_id: str, run_id: UUID, wait_id: str, value: JsonValue) -> None:
        """提交任务正在等待的输入。

        Args:
            tenant_id: 租户编号。
            run_id: 任务编号。
            wait_id: 等待编号。
            value: 已校验的输入。
        """
        await self.database.call(
            "SELECT agentweft.submit_input(%s, %s, %s, %s)",
            *(tenant_id, run_id, wait_id, Jsonb(value)),
        )
