"""数据库通知。只用于减少轮询延迟，丢失通知不影响正确性。"""

import asyncio
import logging
from collections import defaultdict
from collections.abc import Iterator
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


class Signals:
    """一个进程共用一条监听连接，把通知分发给等待者。

    连接使用会话级功能，因此不能经过事务级连接池代理。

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

    async def listen(self) -> None:
        """持续监听直到被取消，断开后自动重连。"""
        while True:
            try:
                async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
                    await conn.execute(f"LISTEN {_EVENTS}")
                    await conn.execute(f"LISTEN {_READY}")
                    self._notify_all()
                    async for notice in conn.notifies():
                        self._notify(notice.payload)
            except psycopg.Error:
                _log.warning("监听数据库通知中断，改为轮询并尝试重连")
            await asyncio.sleep(_RECONNECT_S)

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
