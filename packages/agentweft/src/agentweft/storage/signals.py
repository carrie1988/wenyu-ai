"""数据库通知。只用于减少轮询延迟，丢失通知不影响正确性。

状态变化的通知由数据库函数随事务发出。追加事件最频繁，它的通知改为提交之后由本模块合并发出，
因为带通知的事务在提交时全库逐个进行，会让所有写入排队等待落盘。
"""

import asyncio
import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager

import psycopg

# 本模块的日志。
_log = logging.getLogger(__name__)
# 任务事件的通知频道，内容为任务编号；请求取消执行中的任务时为 `cancel:任务编号`。
_EVENTS = "agentweft_events"
# 有新任务或动作可领取的通知频道，内容为表名。
_READY = "agentweft_ready"
# 连接断开后的重连间隔，单位秒。
_RECONNECT_S = 1.0


type _Connection = psycopg.AsyncConnection[tuple[object, ...]]


class Signals:
    """一个进程共用一条监听连接和一条发送连接，把通知分发给等待者。

    监听使用会话级功能，因此不能经过事务级连接池代理。

    Attributes:
        dsn: 连接串。
    """

    def __init__(self, dsn: str) -> None:
        """指定连接，不立即监听。

        Args:
            dsn: 连接串。
        """
        self.dsn = dsn
        self._waiting: dict[str, set[asyncio.Event]] = defaultdict(set)
        self._outgoing: set[str] = set()
        self._has_outgoing = asyncio.Event()

    @contextmanager
    def subscribe(self, topic: str) -> Iterator[asyncio.Event]:
        """订阅一个主题。必须先订阅再查询数据库，才不会漏掉两者之间的变化。

        Args:
            topic: 任务编号、`cancel:任务编号`，或表名 `runs`、`actions`。

        Yields:
            收到通知时被设置的事件，由调用方清除。
        """
        event = asyncio.Event()
        self._waiting[topic].add(event)
        try:
            yield event
        finally:
            self._waiting[topic].discard(event)
            if not self._waiting[topic]:
                del self._waiting[topic]

    def announce(self, run_id: str) -> None:
        """在事件提交之后通知其他进程。立即返回，短时间内的多次通知会合并。

        Args:
            run_id: 有新事件的任务。
        """
        self._outgoing.add(run_id)
        self._has_outgoing.set()

    async def run(self) -> None:
        """持续监听与发送，直到被取消。连接断开后自动重连。"""
        async with asyncio.TaskGroup() as group:
            group.create_task(self._reconnecting(self._listen))
            group.create_task(self._reconnecting(self._send))

    async def _reconnecting(self, job: Callable[[_Connection], Awaitable[None]]) -> None:
        """反复建立连接并执行一项工作。

        Args:
            job: 使用连接的工作，连接断开时抛出数据库错误。
        """
        while True:
            try:
                async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
                    await job(conn)
            except Exception as error:
                # 不只处理数据库错误：监听一旦停止，全部等待都会悄悄退化成轮询。
                _log.warning("数据库通知中断（%s），改为轮询并尝试重连", type(error).__name__)
            await asyncio.sleep(_RECONNECT_S)

    async def _listen(self, conn: _Connection) -> None:
        """把收到的通知分发给等待者。

        Args:
            conn: 专用连接。
        """
        await conn.execute(f"LISTEN {_EVENTS}")
        await conn.execute(f"LISTEN {_READY}")
        self._notify_all()
        async for notice in conn.notifies():
            self._notify(notice.payload)

    async def _send(self, conn: _Connection) -> None:
        """合并发送 `announce` 登记的通知。

        Args:
            conn: 专用连接。
        """
        # 通知允许丢失，不等待落盘，排队时间因此只有微秒级。
        await conn.execute("SET synchronous_commit = off")
        while True:
            await self._has_outgoing.wait()
            self._has_outgoing.clear()
            topics, self._outgoing = list(self._outgoing), set()
            await conn.execute(
                "SELECT pg_notify(%s, topic) FROM unnest(%s::text[]) AS topic", (_EVENTS, topics)
            )

    def _notify(self, topic: str) -> None:
        """唤醒一个主题的全部等待者。

        Args:
            topic: 主题。
        """
        for event in self._waiting.get(topic, ()):
            event.set()

    def _notify_all(self) -> None:
        """唤醒全部等待者。重连后调用，因为断开期间的通知已经丢失。"""
        for topic in self._waiting:
            self._notify(topic)


async def wait(event: asyncio.Event, timeout_s: float) -> None:
    """等待通知或超时，并清除事件。

    Args:
        event: 由 `subscribe` 得到的事件。
        timeout_s: 最长等待时间，单位秒。
    """
    try:
        await asyncio.wait_for(event.wait(), timeout_s)
    except TimeoutError:
        return
    event.clear()
