"""按序号续读任务事件。"""

import time
from collections.abc import AsyncGenerator
from uuid import UUID

from agentweft.contracts import EventKind, RunEvent
from agentweft.storage.runs import RunViews
from agentweft.storage.signals import Signals, wait

# 终态事件，出现后不会再有新事件。
FINAL_KINDS = frozenset({EventKind.SUCCEEDED, EventKind.FAILED, EventKind.CANCELLED})


class Feed:
    """收到通知立即读取，通知丢失时按固定间隔读取。

    Attributes:
        views: 任务查询。
        signals: 数据库通知。
        poll_s: 兜底查询间隔，单位秒。
    """

    def __init__(self, views: RunViews, signals: Signals, poll_s: float = 2.0) -> None:
        """绑定依赖。

        Args:
            views: 任务查询。
            signals: 数据库通知。
            poll_s: 兜底查询间隔，单位秒。
        """
        self.views = views
        self.signals = signals
        self.poll_s = poll_s

    async def follow(
        self,
        tenant_id: str,
        run_id: UUID,
        after: int = 0,
        timeout_s: float = float("inf"),
        *,
        finished: bool = False,
    ) -> AsyncGenerator[RunEvent | None]:
        """从指定序号之后开始读取，直到任务结束或超时。

        Args:
            tenant_id: 租户编号。
            run_id: 任务编号。
            after: 已收到的最后一个序号。
            timeout_s: 最长跟随时间，单位秒。
            finished: 调用前任务是否已经结束。此时不会再有新事件，读完即返回。

        Yields:
            序号连续的事件；一段时间没有新事件时产生 None，供调用方发送心跳。
        """
        ends_at = time.monotonic() + timeout_s
        with self.signals.subscribe(str(run_id)) as changed:
            while True:
                events = await self.views.events(tenant_id, run_id, after)
                for event in events:
                    yield event
                    after = event.seq
                    if event.kind in FINAL_KINDS:
                        return
                if events:
                    continue
                if finished:
                    return
                remaining_s = ends_at - time.monotonic()
                if remaining_s <= 0:
                    return
                yield None
                await wait(changed, min(self.poll_s, remaining_s))
