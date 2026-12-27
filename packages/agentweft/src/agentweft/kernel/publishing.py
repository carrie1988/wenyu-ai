"""把进度与文字交给调用方：短请求直接转发，长任务合并后写入数据库。"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Protocol

from pydantic import JsonValue

from agentweft.contracts import EventKind
from agentweft.storage.runs import Lease, RunStore

# 业务代码可以发送的事件类型，其余类型只能由框架产生。
BUSINESS_KINDS = frozenset(
    {EventKind.PROGRESS, EventKind.TEXT_DELTA, EventKind.TEXT_REPLACE, EventKind.ARTIFACT}
)

type Payload = dict[str, JsonValue]


class Publisher(Protocol):
    """事件去向。"""

    async def publish(self, kind: EventKind, payload: Payload) -> None:
        """发送一个事件。

        Args:
            kind: 事件类型。
            payload: 事件内容。
        """
        ...


class Forwarder:
    """短请求的事件去向：立即交给一个函数处理。

    Attributes:
        send: 处理函数。
    """

    def __init__(self, send: Callable[[EventKind, Payload], Awaitable[None]]) -> None:
        """绑定处理函数。

        Args:
            send: 处理函数。
        """
        self.send = send

    async def publish(self, kind: EventKind, payload: Payload) -> None:
        """转发一个事件。

        Args:
            kind: 事件类型。
            payload: 事件内容。
        """
        await self.send(kind, payload)


async def discard(kind: EventKind, payload: Payload) -> None:
    """丢弃事件，用于调用方不需要流式输出的场合。

    Args:
        kind: 事件类型。
        payload: 事件内容。
    """


class EventBuffer:
    """长任务的事件去向。相邻的文字增量合并成一条，按时间或数量写入。

    Attributes:
        runs: 任务存取。
        lease: 本次执行权。
        interval_s: 最长缓冲时间，单位秒。
    """

    # 达到该数量时立即写入。
    limit = 50

    def __init__(self, runs: RunStore, lease: Lease, interval_s: float = 0.3) -> None:
        """创建空缓冲。

        Args:
            runs: 任务存取。
            lease: 本次执行权。
            interval_s: 最长缓冲时间，单位秒。
        """
        self.runs = runs
        self.lease = lease
        self.interval_s = interval_s
        self._pending: list[dict[str, JsonValue]] = []
        self._timer: asyncio.Task[None] | None = None
        self._writing = asyncio.Lock()
        self._failure: Exception | None = None

    async def publish(self, kind: EventKind, payload: Payload) -> None:
        """加入缓冲。

        Args:
            kind: 事件类型。
            payload: 事件内容。

        Raises:
            Exception: 之前的后台写入已失败。
        """
        if self._failure:
            raise self._failure
        last = self._pending[-1] if self._pending else None
        if last and kind is EventKind.TEXT_DELTA and last["kind"] == kind.value:
            merged = last["payload"]
            assert isinstance(merged, dict)  # noqa: S101 收窄类型，内容由本类写入
            merged["text"] = f"{merged.get('text', '')}{payload.get('text', '')}"
        else:
            self._pending.append({"kind": kind.value, "payload": dict(payload)})
        if len(self._pending) >= self.limit:
            await self.flush()
        elif self._timer is None:
            self._timer = asyncio.create_task(self._flush_later())

    async def flush(self) -> None:
        """写入全部缓冲内容。任务进入等待或结束前必须调用。

        Raises:
            Exception: 写入失败，包括租约已失效。
        """
        if self._failure:
            raise self._failure
        async with self._writing:
            if self._pending:
                batch, self._pending = self._pending, []
                await self.runs.append(self.lease, batch)

    async def close(self) -> None:
        """停止后台写入，丢弃尚未写入的内容。"""
        if self._timer:
            self._timer.cancel()

    async def _flush_later(self) -> None:
        """等待缓冲时间后写入。失败时记录下来，由下一次调用抛出。"""
        await asyncio.sleep(self.interval_s)
        self._timer = None
        try:
            await self.flush()
        except Exception as error:
            self._failure = error
