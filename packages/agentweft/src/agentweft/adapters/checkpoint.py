"""带租约围栏的 LangGraph 检查点。

上游的 PostgreSQL 检查点不知道任务租约，失租后恢复的旧进程可以覆盖新进程的结果。
这里在写入检查点的同一事务内先锁定任务行并核对代次，核对失败时整笔写入回滚。
"""

from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import UUID

import psycopg
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncCursor, sql
from psycopg.rows import DictRow, dict_row

from agentweft.storage.database import Connection, Database

# 检查点所在的模式，与业务表分开授权。
CHECKPOINT_SCHEMA = "agentweft_checkpoint"
# 检查点元数据中的键，值为内容来自哪个任务。带有它的检查点还没有收到新的输入。
COPIED_FROM = "agentweft_copied_from"
# 授权与清理函数。检查点的 `thread_id` 就是任务编号；任务结束已久或已被删除时，检查点不再需要。
_ACCESS = """
GRANT USAGE ON SCHEMA agentweft_checkpoint TO aw_worker;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA agentweft_checkpoint TO aw_worker;
CREATE OR REPLACE FUNCTION agentweft.prune_checkpoints(p_keep interval, p_limit integer)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER
SET search_path = agentweft_checkpoint, pg_temp AS $$
DECLARE v_threads text[];
BEGIN
    SELECT coalesce(array_agg(thread_id), '{}') INTO v_threads FROM (
        SELECT DISTINCT c.thread_id FROM checkpoints c WHERE NOT EXISTS (
            SELECT 1 FROM agentweft.runs r WHERE r.run_id::text = c.thread_id
               AND (r.finished_at IS NULL OR r.finished_at >= clock_timestamp() - p_keep))
         LIMIT p_limit) old;
    DELETE FROM checkpoint_writes WHERE thread_id = ANY (v_threads);
    DELETE FROM checkpoint_blobs WHERE thread_id = ANY (v_threads);
    DELETE FROM checkpoints WHERE thread_id = ANY (v_threads);
    RETURN cardinality(v_threads);
END $$;
REVOKE ALL ON FUNCTION agentweft.prune_checkpoints FROM PUBLIC;
GRANT EXECUTE ON FUNCTION agentweft.prune_checkpoints TO aw_admin;
"""


async def prepare_checkpoints(dsn: str) -> None:
    """创建检查点表并授权。表结构由上游自带的迁移维护。

    Worker 没有删除权限，因此即使误用上游的清理方法也不会生效。

    Args:
        dsn: 数据库所有者的连接串。
    """
    schema = sql.Identifier(CHECKPOINT_SCHEMA)
    conn: Connection
    async with await psycopg.AsyncConnection.connect(
        dsn, autocommit=True, row_factory=dict_row
    ) as conn:
        await conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(schema))
        await conn.execute(sql.SQL("SET search_path = {}").format(schema))
        await AsyncPostgresSaver(conn).setup()
        await conn.execute(_ACCESS)


class FencedCheckpointSaver(AsyncPostgresSaver):
    """只允许当前租约持有者写入的检查点。每次领取任务后新建，不跨任务复用。

    读取沿用上游实现，只加上时限。删除、复制和清理类方法会绕过围栏，因此全部禁用，
    数据保留由 `prune` 命令负责。

    Attributes:
        database: 检查点所在的数据库。
        tenant_id: 任务所属租户。
        run_id: 任务编号，同时作为 LangGraph 的 thread_id。
        epoch: 领取任务时得到的租约代次。
    """

    def __init__(
        self,
        database: Database,
        tenant_id: str,
        run_id: UUID,
        epoch: int,
        progressed: Callable[[], None] | None = None,
    ) -> None:
        """绑定一次租约。

        Args:
            database: 检查点所在的数据库。
            tenant_id: 任务所属租户。
            run_id: 任务编号。
            epoch: 租约代次。
            progressed: 每次写入新检查点之后调用，表示任务有了新进展。
        """
        super().__init__(database.pool)
        self.database = database
        self.tenant_id = tenant_id
        self.run_id = run_id
        self.epoch = epoch
        self._progressed = progressed

    @asynccontextmanager
    async def _cursor(self, *, pipeline: bool = False) -> AsyncGenerator[AsyncCursor[DictRow]]:
        """取得读取用的游标。上游直接使用连接池，数据库没有应答时会一直等待。

        Args:
            pipeline: 未使用。只有写入需要，写入不经过这里。

        Yields:
            游标。
        """
        async with (
            self.database.session() as conn,
            conn.cursor(binary=True, row_factory=dict_row) as cursor,
        ):
            yield cursor

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """核对租约后保存检查点。

        Args:
            config: LangGraph 运行配置。
            checkpoint: 检查点内容。
            metadata: 检查点元数据。
            new_versions: 本次变化的通道版本。

        Returns:
            指向新检查点的配置。

        Raises:
            LeaseLostError: 租约已失效，检查点未写入。
        """
        async with self.database.session() as conn, conn.transaction():
            await conn.execute(
                "SELECT agentweft.mark_progress(%s, %s, %s)",
                (self.tenant_id, self.run_id, self.epoch),
            )
            saved = await AsyncPostgresSaver(conn, serde=self.serde).aput(
                config, checkpoint, metadata, new_versions
            )
        if self._progressed:
            self._progressed()
        return saved

    async def adopt(
        self, saved: CheckpointTuple, namespace: str, values: Mapping[str, Any]
    ) -> None:
        """把另一个任务的检查点作为当前任务的起点。

        Args:
            saved: 另一个任务的检查点。
            namespace: 图所在的命名空间，主图为空。
            values: 增量通道的完整内容，检查点中只保存了它们变化的部分。

        Raises:
            LeaseLostError: 租约已失效，检查点未写入。
        """
        checkpoint = saved.checkpoint.copy()
        checkpoint["channel_values"] = {**checkpoint["channel_values"], **values}
        metadata = {
            "source": "fork",
            "step": saved.metadata.get("step", 0),
            "parents": {},
            COPIED_FROM: saved.config["configurable"]["thread_id"],
        }
        target: RunnableConfig = {
            "configurable": {"thread_id": str(self.run_id), "checkpoint_ns": namespace}
        }
        await self.aput(
            target, checkpoint, cast(CheckpointMetadata, metadata), checkpoint["channel_versions"]
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """核对租约后保存节点的中间写入。

        Args:
            config: LangGraph 运行配置。
            writes: 通道写入列表。
            task_id: LangGraph 任务编号。
            task_path: LangGraph 任务路径。

        Raises:
            LeaseLostError: 租约已失效，内容未写入。
        """
        async with self.database.session() as conn, conn.transaction():
            await conn.execute(
                "SELECT agentweft.hold_lease(%s, %s, %s)", (self.tenant_id, self.run_id, self.epoch)
            )
            await AsyncPostgresSaver(conn, serde=self.serde).aput_writes(
                config, writes, task_id, task_path
            )

    async def adelete_thread(self, thread_id: str) -> None:
        """禁用：线上进程不删除检查点。

        Args:
            thread_id: 未使用。

        Raises:
            NotImplementedError: 始终抛出。
        """
        raise NotImplementedError("检查点清理由运维任务负责")

    async def adelete_for_runs(self, run_ids: Sequence[str]) -> None:
        """禁用：线上进程不删除检查点。

        Args:
            run_ids: 未使用。

        Raises:
            NotImplementedError: 始终抛出。
        """
        raise NotImplementedError("检查点清理由运维任务负责")

    async def acopy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        """禁用：上游没有实现，而且会写入没有租约保护的任务。接着旧任务继续时使用 `adopt`。

        Args:
            source_thread_id: 未使用。
            target_thread_id: 未使用。

        Raises:
            NotImplementedError: 始终抛出。
        """
        raise NotImplementedError("请用 run_graph 的 continues 参数接着旧任务继续")

    async def aprune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        """禁用：线上进程不清理检查点。

        Args:
            thread_ids: 未使用。
            strategy: 未使用。

        Raises:
            NotImplementedError: 始终抛出。
        """
        raise NotImplementedError("检查点清理由运维任务负责")
