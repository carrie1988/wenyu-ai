"""任务事件的缓冲写入：应答丢失不重复，数据库没有响应时不堆积。"""

import asyncio
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, cast

from agentweft.contracts import EventKind
from agentweft.kernel.publishing import EventBuffer
from agentweft.storage.database import Database
from agentweft.storage.errors import DatabaseUnavailableError
from agentweft.storage.runs import Lease, RunStore
from tests.kernel import Kernel


class _Stalled:
    """一直没有应答的数据库。

    Attributes:
        waiting: 正在等待应答的写入数。
        highest: 同时等待的最大数量。
    """

    def __init__(self) -> None:
        """准备计数。"""
        self.waiting = 0
        self.highest = 0

    async def append(self, *_: object) -> None:
        """等到被取消为止。

        Args:
            _: 未使用。
        """
        self.waiting += 1
        self.highest = max(self.highest, self.waiting)
        try:
            await asyncio.sleep(60)
        finally:
            self.waiting -= 1


def _buffer(runs: Any, lease: Lease) -> EventBuffer:
    """创建缓冲时间很短的事件缓冲。

    Args:
        runs: 任务存取。
        lease: 执行权。

    Returns:
        事件缓冲。
    """
    return EventBuffer(cast(RunStore, runs), lease, lambda _: None, interval_s=0.01)


def test_unresponsive_database_does_not_pile_up_writers() -> None:
    """数据库没有应答时，同一时间只有一个后台写入；关闭后不留下任何任务。"""

    async def scenario() -> None:
        """在写入一直没有应答时持续发布。"""
        runs = _Stalled()
        events = _buffer(runs, Lease("t", uuid.uuid4(), 1))
        for index in range(20):
            await events.publish(EventKind.PROGRESS, {"step": index})
            await asyncio.sleep(0.02)
        assert runs.highest == 1
        assert len(asyncio.all_tasks()) == 2
        await events.close()
        await asyncio.sleep(0.01)
        assert (runs.waiting, len(asyncio.all_tasks())) == (0, 1)

    asyncio.run(scenario())


def test_lost_reply_does_not_duplicate_events(kernel: Kernel) -> None:
    """事件已写入而应答丢失时，重发不会写第二份；期间新增的事件不会漏掉。"""
    run = kernel.running()

    class Forgetful(RunStore):
        """第一次写入成功，但应答没有送达。"""

        # 是否已经丢失过一次应答。
        lost = asyncio.Event()

        async def append(
            self, lease: Lease, batch: uuid.UUID, events: Sequence[Mapping[str, Any]]
        ) -> None:
            """写入后丢弃第一次的应答。"""
            await super().append(lease, batch, events)
            if not self.lost.is_set():
                self.lost.set()
                raise DatabaseUnavailableError

    async def scenario() -> None:
        """应答丢失之后继续发布。"""
        database = Database(kernel.database.dsn("dev_worker"))
        await database.open()
        runs = Forgetful(database)
        events = _buffer(runs, Lease(kernel.tenant, *run))
        await events.publish(EventKind.TEXT_DELTA, {"text": "一"})
        await asyncio.wait_for(runs.lost.wait(), 5)
        await events.publish(EventKind.TEXT_DELTA, {"text": "二"})
        await events.flush()
        await events.close()
        await database.close()

    asyncio.run(scenario())
    rows = kernel.owner(
        "SELECT seq, payload ->> 'text' FROM agentweft.run_events "
        "WHERE run_id = %s AND kind = 'text.delta' ORDER BY seq",
        run[0],
    )
    assert rows == [(3, "一"), (4, "二")]
