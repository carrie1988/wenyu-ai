"""带租约围栏的 LangGraph 检查点。

上游的 PostgreSQL 检查点不知道任务租约，失租后恢复的旧进程可以覆盖新进程的结果。
这里在写入检查点的同一事务内先锁定任务行并核对代次，核对失败时整笔写入回滚。
"""

from collections.abc import Sequence
from typing import Any
from uuid import UUID

import psycopg
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import sql
from psycopg.rows import dict_row

from agentweft.storage.database import Connection, Pool
from agentweft.storage.errors import translate

# 检查点所在的模式，与业务表分开授权。
CHECKPOINT_SCHEMA = "agentweft_checkpoint"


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
        await conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO aw_worker").format(schema))
        await conn.execute(
            sql.SQL("GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA {} TO aw_worker").format(
                schema
            )
        )


class FencedCheckpointSaver(AsyncPostgresSaver):
    """只允许当前租约持有者写入的检查点。每次领取任务后新建，不跨任务复用。

    读取沿用上游实现。删除、复制和清理类方法会绕过围栏，因此全部禁用，
    数据保留由独立的运维任务负责。

    Attributes:
        pool: 数据库连接池，连接必须使用自动提交与字典行。
        tenant_id: 任务所属租户。
        run_id: 任务编号，同时作为 LangGraph 的 thread_id。
        epoch: 领取任务时得到的租约代次。
    """

    def __init__(self, pool: Pool, tenant_id: str, run_id: UUID, epoch: int) -> None:
        """绑定一次租约。

        Args:
            pool: 数据库连接池。
            tenant_id: 任务所属租户。
            run_id: 任务编号。
            epoch: 租约代次。
        """
        super().__init__(pool)
        self.pool = pool
        self.tenant_id = tenant_id
        self.run_id = run_id
        self.epoch = epoch

    async def _hold_lease(self, conn: Connection) -> None:
        """在当前事务内锁定任务行并核对代次，锁保持到事务结束。

        Args:
            conn: 已开启事务的连接。

        Raises:
            LeaseLostError: 租约已失效。
        """
        try:
            await conn.execute(
                "SELECT agentweft.hold_lease(%s, %s, %s)", (self.tenant_id, self.run_id, self.epoch)
            )
        except psycopg.Error as error:
            raise translate(error) from error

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
        async with self.pool.connection() as conn, conn.transaction():
            await self._hold_lease(conn)
            return await AsyncPostgresSaver(conn, serde=self.serde).aput(
                config, checkpoint, metadata, new_versions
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
        async with self.pool.connection() as conn, conn.transaction():
            await self._hold_lease(conn)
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
        """禁用：复制会写入没有租约保护的任务。

        Args:
            source_thread_id: 未使用。
            target_thread_id: 未使用。

        Raises:
            NotImplementedError: 始终抛出。
        """
        raise NotImplementedError("不支持复制任务")

    async def aprune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        """禁用：线上进程不清理检查点。

        Args:
            thread_ids: 未使用。
            strategy: 未使用。

        Raises:
            NotImplementedError: 始终抛出。
        """
        raise NotImplementedError("检查点清理由运维任务负责")
