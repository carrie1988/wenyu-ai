"""控制面：登记发布版本、应用实例、连接器与停用开关。使用独立的数据库账号。"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, LiteralString

from psycopg.types.json import Jsonb

from agentweft.contracts import ConnectorCapability
from agentweft.storage.database import Database

# 可以清理的数据，以及一次删除一批的函数。
_PRUNE: Mapping[str, LiteralString] = {
    "runs": "SELECT agentweft.prune_runs(make_interval(days => %s), %s) AS pruned",
    "checkpoints": "SELECT agentweft.prune_checkpoints(make_interval(days => %s), %s) AS pruned",
    "sessions": "SELECT agentweft.prune_sessions(make_interval(days => %s), %s) AS pruned",
}
# 每批删除的数量，使单次事务保持简短。
_PRUNE_BATCH = 500


@dataclass(frozen=True, slots=True, kw_only=True)
class InstanceRow:
    """一个应用实例的登记内容。

    Attributes:
        tenant_id: 租户编号。
        instance_id: 实例编号，出现在接口路径中。
        release_id: 新任务使用的发布版本。
        config: 绑定配置，只含引用。
        max_running: 同时运行的长任务上限。
        max_queued: 排队上限。
        enabled: 是否启用。
    """

    tenant_id: str
    instance_id: str
    release_id: str
    config: Mapping[str, Any]
    max_running: int = 20
    max_queued: int = 1000
    enabled: bool = True


class ControlStore:
    """控制面的写入与全部进程共用的配置读取。

    Attributes:
        database: 所在数据库。写入需要控制面角色，读取任意运行角色均可。
    """

    def __init__(self, database: Database) -> None:
        """绑定数据库。

        Args:
            database: 所在数据库。
        """
        self.database = database

    async def register_release(
        self, release_id: str, app_id: str, manifest: Mapping[str, Any], digest: str
    ) -> None:
        """登记发布版本。版本不可变，重复登记时内容必须一致。

        Args:
            release_id: 发布版本编号。
            app_id: 应用名称。
            manifest: 版本内容说明。
            digest: 版本内容摘要。

        Raises:
            ValueError: 同一编号已登记为不同内容。
        """
        await self.database.call(
            "INSERT INTO agentweft.releases (release_id, app_id, manifest, manifest_digest) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
            *(release_id, app_id, Jsonb(manifest), digest),
        )
        rows = await self.database.call(
            "SELECT manifest_digest FROM agentweft.releases WHERE release_id = %s", release_id
        )
        if rows[0]["manifest_digest"] != digest:
            raise ValueError(f"发布版本 {release_id} 已登记为不同内容，请使用新的版本号")

    async def save_instance(self, row: InstanceRow) -> None:
        """新增或更新应用实例。更新后配置版本加 1，各进程在刷新周期内生效。

        Args:
            row: 登记内容。
        """
        await self.database.call(
            "INSERT INTO agentweft.app_instances AS i (tenant_id, instance_id, release_id, "
            "config, max_running, max_queued, enabled) VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (tenant_id, instance_id) DO UPDATE SET release_id = excluded.release_id, "
            "config = excluded.config, config_version = i.config_version + 1, "
            "max_running = excluded.max_running, max_queued = excluded.max_queued, "
            "enabled = excluded.enabled",
            *(row.tenant_id, row.instance_id, row.release_id, Jsonb(row.config)),
            *(row.max_running, row.max_queued, row.enabled),
        )

    async def register_connector(
        self, operation: str, environment: str, capability: ConnectorCapability
    ) -> None:
        """登记写动作连接器。生产环境缺少证据编号时由数据库拒绝。

        Args:
            operation: 写动作名称。
            environment: `simulator`、`staging` 或 `production`。
            capability: 下游能力。
        """
        await self.database.call(
            "INSERT INTO agentweft.connectors (operation, environment, recovery, settle, "
            "evidence_ref) VALUES (%s, %s, %s, make_interval(secs => %s), %s) "
            "ON CONFLICT (operation, environment) DO UPDATE SET recovery = excluded.recovery, "
            "settle = excluded.settle, evidence_ref = excluded.evidence_ref",
            *(operation, environment, capability.recovery.value, capability.settle_s),
            capability.evidence_ref,
        )

    async def switch(
        self, tenant_id: str, kind: str, name: str, *, disabled: bool, by: str, reason: str
    ) -> None:
        """停用或恢复一项能力。

        Args:
            tenant_id: 租户编号。
            kind: `tool`、`operation`、`skill` 或 `model`。
            name: 能力名称。
            disabled: True 为停用，False 为恢复。
            by: 操作人。
            reason: 原因。
        """
        if disabled:
            await self.database.call(
                "INSERT INTO agentweft.switches (tenant_id, kind, name, disabled_by, reason) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                *(tenant_id, kind, name, by, reason),
            )
        else:
            await self.database.call(
                "DELETE FROM agentweft.switches WHERE tenant_id = %s AND kind = %s AND name = %s",
                *(tenant_id, kind, name),
            )

    async def prune(self, kind: str, keep_days: int) -> int:
        """删除超过保留期限的数据，不能恢复。

        Args:
            kind: `runs`、`checkpoints` 或 `sessions`。
            keep_days: 保留天数。任务与检查点从任务结束时计算，会话从最后使用时计算。

        Returns:
            删除的任务或会话数量。
        """
        total, batch = 0, _PRUNE_BATCH
        while batch == _PRUNE_BATCH:
            rows = await self.database.call(_PRUNE[kind], keep_days, _PRUNE_BATCH)
            batch = int(rows[0]["pruned"])
            total += batch
        return total

    async def instances(self) -> list[dict[str, Any]]:
        """读取全部应用实例。

        Returns:
            实例登记内容，附带所属应用名称。
        """
        return await self.database.call(
            "SELECT i.tenant_id, i.instance_id, i.release_id, r.app_id, i.config, i.enabled "
            "FROM agentweft.app_instances i JOIN agentweft.releases r USING (release_id)"
        )

    async def switches(self) -> set[tuple[str, str, str]]:
        """读取全部停用开关。

        Returns:
            租户、类型、名称的集合。
        """
        rows = await self.database.call("SELECT tenant_id, kind, name FROM agentweft.switches")
        return {(row["tenant_id"], row["kind"], row["name"]) for row in rows}


async def read_health(database: Database) -> dict[str, float]:
    """读取运行健康快照。

    Args:
        database: 任意运行角色的数据库。

    Returns:
        指标名到数值，例如排队数量与转人工的动作数。
    """
    rows = await database.call("SELECT name, value FROM agentweft.health()")
    return {row["name"]: row["value"] for row in rows}
