"""把进度与文字交给调用方：短请求直接转发，长任务合并后写入数据库。"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Protocol
from uuid import uuid4

from pydantic import JsonValue

from agentweft.contracts import EventKind
from agentweft.storage.documents import displayable, encode
from agentweft.storage.errors import DatabaseUnavailableError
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
    """长任务的事件去向。相邻的同类文字增量合并成一条，按时间或数量写入。

    Attributes:
        runs: 任务存取。
        lease: 本次执行权。
        announce: 事件提交后通知正在续读的调用方，参数为任务编号。
        interval_s: 最长缓冲时间，单位秒。
    """

    # 达到该数量时立即写入。
    limit = 50

    def __init__(
        self,
        runs: RunStore,
        lease: Lease,
        announce: Callable[[str], None],
        interval_s: float = 0.3,
    ) -> None:
        """创建空缓冲。

        Args:
            runs: 任务存取。
            lease: 本次执行权。
            announce: 事件提交后通知正在续读的调用方。
            interval_s: 最长缓冲时间，单位秒。
        """
        self.runs = runs
        self.lease = lease
        self.announce = announce
        self.interval_s = interval_s
        self._pending: list[dict[str, JsonValue]] = []
        # 正在写入的一批。没有收到应答时原样重发，编号不变，数据库据此识别已经写入的内容。
        self._sending: list[dict[str, JsonValue]] = []
        self._batch = uuid4()
        self._timer: asyncio.Task[None] | None = None
        self._writing = asyncio.Lock()
        self._failure: Exception | None = None

    async def publish(self, kind: EventKind, payload: Payload) -> None:
        """加入缓冲。

        Args:
            kind: 事件类型。
            payload: 事件内容。文字中数据库不能保存的字符会被替换，它们也没有显示意义。

        Raises:
            UnstorableError: 内容不能保存为 JSON。立即报错才能指出是哪次调用。
            Exception: 之前的后台写入已失败。
        """
        if self._failure:
            raise self._failure
        if isinstance(text := payload.get("text"), str):
            payload = {**payload, "text": displayable(text)}
        encode(payload)
        if not (kind is EventKind.TEXT_DELTA and self._continued(payload)):
            self._pending.append({"kind": kind.value, "payload": dict(payload)})
        if len(self._pending) >= self.limit:
            await self.flush()
        elif self._timer is None:
            self._timer = asyncio.create_task(self._flush_later())

    def _continued(self, payload: Payload) -> bool:
        """把文字接在上一条之后。除文字外的内容不同时不能合并，例如来自不同的子 Agent。

        Args:
            payload: 新的文字增量。

        Returns:
            是否已经合并。
        """
        if not self._pending or self._pending[-1]["kind"] != EventKind.TEXT_DELTA.value:
            return False
        last = self._pending[-1]["payload"]
        assert isinstance(last, dict)  # noqa: S101 收窄类型，内容由本类写入
        if {**last, "text": ""} != {**payload, "text": ""}:
            return False
        last["text"] = f"{last.get('text', '')}{payload.get('text', '')}"
        return True

    async def flush(self) -> None:
        """写入全部缓冲内容。任务进入等待或结束前必须调用。

        Raises:
            DatabaseUnavailableError: 数据库暂时不可用，内容仍然保留，可以再次调用。
            Exception: 执行权已失效，或之前的后台写入已失败。
        """
        if self._failure:
            raise self._failure
        async with self._writing:
            while self._sending or self._pending:
                if not self._sending:
                    self._sending, self._pending = self._pending, []
                    self._batch = uuid4()
                await self.runs.append(self.lease, self._batch, self._sending)
                self._sending = []
                self.announce(str(self.lease.target_id))

    async def close(self) -> None:
        """停止后台写入，丢弃尚未写入的内容。"""
        if self._timer:
            self._timer.cancel()

    async def _flush_later(self) -> None:
        """每隔缓冲时间写入一次，直到没有内容。

        数据库暂时不可用时稍后再试，其他失败由下一次调用抛出。
        """
        while self._sending or self._pending:
            await asyncio.sleep(self.interval_s)
            try:
                await self.flush()
            except DatabaseUnavailableError:
                continue
            except Exception as error:
                self._failure = error
                break
        self._timer = None
