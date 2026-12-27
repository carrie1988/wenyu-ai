"""连接池与基本调用方式。"""

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Any, LiteralString
from weakref import WeakKeyDictionary

import psycopg
from psycopg import errors
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import set_json_dumps
from psycopg_pool import AsyncConnectionPool

from agentweft.storage.documents import encode
from agentweft.storage.errors import DatabaseUnavailableError, translate

# 遇到死锁时的最多执行次数。锁顺序已经固定，这里只处理极少数的跨任务交叉等待。
_DEADLOCK_ATTEMPTS = 3
# 一次访问从取得连接到返回结果的默认上限，单位秒。正常只需几毫秒，超过说明数据库没有响应。
_RESPONSE_S = 5.0
# 空闲超过该时长的连接在取用前先确认仍然有效，单位秒。每次都确认会多一次往返，吞吐下降三分之一。
_TRUSTED_S = 1.0
# 结果写入失败后的重试间隔，单位秒。
_PERSIST_RETRY_S = 1.0

type Connection = psycopg.AsyncConnection[DictRow]
type Pool = AsyncConnectionPool[Connection]


class Database:
    """一个数据库账号的连接池。每个进程按自己的角色创建一个。

    所有访问都有时限，数据库故障统一表现为 `DatabaseUnavailableError`。

    Attributes:
        dsn: 连接串，使用本进程角色的登录账号。
        pool: 连接池，连接为自动提交、按列名取值。空闲已久的连接取用前会确认仍然有效。
        response_s: 一次访问的时限，单位秒。
    """

    def __init__(
        self,
        dsn: str,
        *,
        max_connections: int = 10,
        search_path: str = "agentweft",
        response_s: float = _RESPONSE_S,
    ) -> None:
        """创建连接池，不立即连接。

        Args:
            dsn: 连接串。
            max_connections: 连接数上限。
            search_path: 默认模式。检查点使用独立模式，需要单独的实例。
            response_s: 一次访问的时限，单位秒。
        """
        self.dsn = dsn
        self.response_s = response_s
        self._used_at: WeakKeyDictionary[Connection, float] = WeakKeyDictionary()
        self.pool: Pool = AsyncConnectionPool(
            dsn,
            min_size=1,
            max_size=max_connections,
            open=False,
            check=self._check_idle,
            configure=_configure,
            # 默认的重连间隔会一直翻倍，长时间中断后要等很久才恢复。到时放弃，由新的请求重新连接。
            reconnect_timeout=response_s,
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

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Connection]:
        """借用一条连接，限制总时长，并把数据库错误转换成框架错误。

        Yields:
            自动提交的连接。

        Raises:
            AgentWeftError: 数据库函数拒绝了请求，或数据库不可用。
            LeaseLostError: 租约已失效。
        """
        try:
            async with asyncio.timeout(self.response_s):
                # 连接是自动提交的，不需要 `pool.connection()` 在归还前再提交一次。
                conn = await self.pool.getconn()
                try:
                    yield conn
                    self._used_at[conn] = time.monotonic()
                finally:
                    if conn.broken:
                        await self._replace_all()
                    await self.pool.putconn(conn)
        except TimeoutError as error:
            raise DatabaseUnavailableError from error
        except psycopg.Error as error:
            if known := translate(error):
                raise known from error
            raise

    async def _check_idle(self, conn: Connection) -> None:
        """确认空闲已久的连接仍然有效。

        Args:
            conn: 即将被借出的连接。
        """
        if time.monotonic() - self._used_at.get(conn, 0.0) > _TRUSTED_S:
            try:
                await AsyncConnectionPool.check_connection(conn)
            finally:
                if conn.broken:
                    await self._replace_all()

    async def _replace_all(self) -> None:
        """一条连接断开时，其余连接多半也已断开，全部换新。

        连接池自己只会逐条发现，而且每发现一条就等待更久，数据库重启后的请求会因此超时。
        """
        await self.pool.drain()

    async def call(self, statement: LiteralString, *args: object) -> list[DictRow]:
        """执行一条独立提交的语句，通常是一次状态函数调用。

        Args:
            statement: SQL 语句，必须是代码中的常量。
            args: 语句参数。

        Returns:
            全部结果行；没有结果集时为空列表。

        Raises:
            AgentWeftError: 数据库函数拒绝了请求，或数据库不可用。
            LeaseLostError: 租约已失效。
        """
        for attempt in range(1, _DEADLOCK_ATTEMPTS + 1):
            try:
                async with self.session() as conn:
                    return await _fetch(conn, statement, args)
            except DatabaseUnavailableError as error:
                deadlocked = isinstance(error.__cause__, errors.DeadlockDetected)
                if not deadlocked or attempt == _DEADLOCK_ATTEMPTS:
                    raise
        raise AssertionError("不会到达")

    @asynccontextmanager
    async def tenant(self, tenant_id: str) -> AsyncIterator[Connection]:
        """开启只能看到一个租户的事务。接口进程的全部查询都必须使用它。

        Args:
            tenant_id: 租户编号。

        Yields:
            已设置租户的连接。
        """
        async with self.session() as conn, conn.transaction():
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


async def persist[T](write: Callable[[], Awaitable[T]], valid_until: float) -> T:
    """写入必须保存的结果，数据库短暂中断时在执行权有效期内重试。

    Args:
        write: 受租约代次保护的写入，重复执行不会产生第二次效果。
        valid_until: 执行权的有效期，使用事件循环时钟。

    Returns:
        写入的返回值。

    Raises:
        DatabaseUnavailableError: 直到执行权失效仍不可用。
    """
    while True:
        try:
            return await write()
        except DatabaseUnavailableError:
            if asyncio.get_running_loop().time() + _PERSIST_RETRY_S >= valid_until:
                raise
            await asyncio.sleep(_PERSIST_RETRY_S)


async def _configure(conn: Connection) -> None:
    """设置新连接写入 JSON 的方式。

    Args:
        conn: 新建的连接。
    """
    set_json_dumps(encode, conn)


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
