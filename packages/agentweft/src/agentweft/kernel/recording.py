"""把长任务一次执行的结论写回数据库：进入等待、交还队列或结束。"""

import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence

from pydantic import JsonValue

from agentweft.contracts import AgentWeftError
from agentweft.kernel.errors import describe
from agentweft.kernel.publishing import EventBuffer
from agentweft.kernel.scope import Tenure
from agentweft.storage.database import persist
from agentweft.storage.runs import FinalState, RunStore

# 本模块的日志。
_log = logging.getLogger(__name__)
# 可重试失败的最多连续次数，超过后任务失败。写入新的检查点或进入等待后重新计数。
MAX_FAILURES = 5
# 重试间隔的起点与上限，单位秒；每次失败翻倍。
_BACKOFF_S, _MAX_BACKOFF_S = 5.0, 300.0


class Recorder:
    """写回一次执行的结论。

    数据库短暂中断时在租约有效期内重试，避免整个任务重跑。

    Attributes:
        runs: 任务存取。
        tenure: 执行权，以及随结论一起保存的内核数据。
        events: 事件缓冲，总是先于结论写入，调用方才不会漏掉最后一段输出。
    """

    def __init__(self, runs: RunStore, tenure: Tenure, events: EventBuffer) -> None:
        """绑定一次执行。

        Args:
            runs: 任务存取。
            tenure: 执行权。
            events: 事件缓冲。
        """
        self.runs = runs
        self.tenure = tenure
        self.events = events

    async def park(self, waits: Sequence[Mapping[str, JsonValue]]) -> None:
        """进入等待并释放执行权。

        Args:
            waits: 当前全部等待条件。
        """
        self.tenure.forget_failures()
        await self._save(lambda: self.runs.park(self.tenure.lease, waits, self.tenure.carried))

    async def fail(self, error: AgentWeftError) -> None:
        """重试或结束任务。

        Args:
            error: 失败原因。
        """
        failures = self.tenure.carried.get("failures", 0) + 1
        retrying = error.retryable and failures <= MAX_FAILURES
        reason, decision = describe(error), "稍后重试" if retrying else "不再重试"
        _log.warning(
            "任务第 %d 次失败，%s: %s %s", failures, decision, reason["code"], reason["message"]
        )
        if not retrying:
            await self.finish("failed", error=reason)
            return
        self.tenure.carried["failures"] = failures
        delay_s = min(_BACKOFF_S * 2 ** (failures - 1), _MAX_BACKOFF_S)
        await self.requeue(max(delay_s, error.retry_after_s or 0.0))

    async def requeue(self, delay_s: float) -> None:
        """交还队列，由任意进程继续。

        Args:
            delay_s: 多久之后可以再次领取，单位秒。
        """
        await self._save(lambda: self.runs.requeue(self.tenure.lease, delay_s, self.tenure.carried))

    async def finish(
        self,
        state: FinalState,
        output: JsonValue = None,
        error: Mapping[str, JsonValue] | None = None,
    ) -> None:
        """写入终态。

        Args:
            state: 终态。
            output: 成功时的结果。
            error: 失败时的错误。
        """
        await self._save(
            lambda: self.runs.finish(self.tenure.lease, state, output, error, self.tenure.carried)
        )

    async def _save(self, write: Callable[[], Awaitable[object]]) -> None:
        """依次写入缓冲的事件与结论。

        Args:
            write: 写入结论。
        """
        await persist(self.events.flush, self.tenure.valid_until)
        await persist(write, self.tenure.valid_until)
