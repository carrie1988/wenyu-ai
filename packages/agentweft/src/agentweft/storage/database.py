"""连接池与基本调用方式。"""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any, LiteralString

import psycopg
from psycopg import errors
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from agentweft.storage.errors import translate

# 遇到死锁时的最多执行次数。锁顺序已经固定，这里只处理极少数的跨任务交叉等待。
_DEADLOCK_ATTEMPTS = 3

type Connection = psycopg.AsyncConnection[DictRow]
type Pool = AsyncConnectionPool[Connection]


class Database:
    """一个数据库账号的连接池。每个进程按自己的角色创建一个。

    Attributes:
        dsn: 连接串，使用本进程角色的登录账号。
        pool: 连接池，连接为自动提交、按列名取值。
    """

    def __init__(
        self, dsn: str, *, max_connections: int = 10, search_path: str = "agentweft"
    ) -> None:
        """创建连接池，不立即连接。

        Args:
            dsn: 连接串。
            max_connections: 连接数上限。
            search_path: 默认模式。检查点使用独立模式，需要单独的实例。
        """
        self.dsn = dsn
        self.pool: Pool = AsyncConnectionPool(
            dsn,
            min_size=1,
            max_size=max_connections,
            open=False,
            kwargs={
                "autocommit": True,
                "row_factory": dict_row,
                "prepare_threshold": 0,
                "options": f"-c search_path={search_path}",
            },
        )

    async def open(self) -> None:
        """建立连接并等待可用。"""
        await self.pool.open(wait=True)

    async def close(self) -> None:
        """关闭全部连接。"""
        await self.pool.close()

    async def call(self, statement: LiteralString, *args: object) -> list[DictRow]:
        """执行一条独立提交的语句，通常是一次状态函数调用。

        Args:
            statement: SQL 语句，必须是代码中的常量。
            args: 语句参数。

        Returns:
            全部结果行；没有结果集时为空列表。

        Raises:
            AgentWeftError: 数据库函数拒绝了请求。
            LeaseLostError: 租约已失效。
        """
        for attempt in range(1, _DEADLOCK_ATTEMPTS + 1):
            try:
                async with self.pool.connection() as conn:
                    return await _fetch(conn, statement, args)
            except errors.DeadlockDetected:
                if attempt == _DEADLOCK_ATTEMPTS:
                    raise
            except psycopg.Error as error:
                raise translate(error) from error
        raise AssertionError("不会到达")

    @asynccontextmanager
    async def tenant(self, tenant_id: str) -> AsyncIterator[Connection]:
        """开启只能看到一个租户的事务。接口进程的全部查询都必须使用它。

        Args:
            tenant_id: 租户编号。

        Yields:
            已设置租户的连接。
        """
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute("SELECT set_config('agentweft.tenant_id', %s, true)", (tenant_id,))
            yield conn

    async def read(self, tenant_id: str, statement: LiteralString, *args: object) -> list[DictRow]:
        """在一个租户范围内查询。

        Args:
            tenant_id: 租户编号。
            statement: SQL 语句，必须是代码中的常量。
            args: 语句参数。

        Returns:
            全部结果行。
        """
        async with self.tenant(tenant_id) as conn:
            return await _fetch(conn, statement, args)


async def _fetch(
    conn: Connection, statement: LiteralString, args: Sequence[object]
) -> list[dict[str, Any]]:
    """执行语句并取回全部结果。

    Args:
        conn: 连接。
        statement: SQL 语句。
        args: 语句参数。

    Returns:
        全部结果行；没有结果集时为空列表。
    """
    cursor = await conn.execute(statement, args)
    return await cursor.fetchall() if cursor.description else []
