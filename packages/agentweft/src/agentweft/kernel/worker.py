"""长任务执行者：领取任务、执行、续租，并把结果写回数据库。"""

import asyncio
import logging
import time
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

import psycopg
from pydantic import JsonValue

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from agentweft.kernel.admission import parse_input
from agentweft.kernel.canonical import to_json
from agentweft.kernel.conversation import Conversation
from agentweft.kernel.errors import Parked, describe
from agentweft.kernel.execution import execute
from agentweft.kernel.limits import Meter
from agentweft.kernel.logcontext import bind_log_context
from agentweft.kernel.publishing import EventBuffer
from agentweft.kernel.scope import RunScope, Tenure
from agentweft.kernel.services import Services
from agentweft.kernel.telemetry import Operation, continue_trace, log_failure
from agentweft.kernel.tools import Caller
from agentweft.storage.errors import LeaseLostError
from agentweft.storage.runs import Lease, RunRecord
from agentweft.storage.signals import wait

# 本模块的日志。
_log = logging.getLogger(__name__)
# 可重试失败的最多连续次数，超过后任务失败。
MAX_FAILURES = 5
# 重试间隔的起点与上限，单位秒；每次失败翻倍。
_BACKOFF_S, _MAX_BACKOFF_S = 5.0, 300.0
# 应用实例配置有问题时，任务多久后重新排队，单位秒。
_MISCONFIGURED_S = 30.0
# 没有任务时的查询间隔，也是定时等待的最大误差，单位秒。
_IDLE_S = 1.0


# 执行被中止的原因。
class Stopped(StrEnum):
    # 用户请求取消。
    CANCELLED = "cancelled"
    # 进程正在退出，任务交给其他 Worker。
    SHUTDOWN = "shutdown"
    # 执行权已失效，其他 Worker 可能已经接手。
    LEASE_LOST = "lease_lost"


class Worker:
    """同时执行多个长任务。

    Attributes:
        services: 内核对象，必须包含检查点数据库。
        name: 执行者名称，用于排障。
        slots: 同时执行的任务数。
        lease_s: 租约时长，也是 Worker 崩溃后其他进程接手的最长等待时间，单位秒。
    """

    def __init__(
        self, services: Services, name: str, *, slots: int = 20, lease_s: float = 30.0
    ) -> None:
        """创建执行者，不开始领取。

        Args:
            services: 内核对象。
            name: 执行者名称。
            slots: 同时执行的任务数。
            lease_s: 租约时长，单位秒。
        """
        self.services = services
        self.name = name
        self.slots = slots
        self.lease_s = lease_s
        self._releases = [
            services.catalog.release_id(name) for name in services.catalog.applications
        ]
        self._stopping = asyncio.Event()
        self._interrupted = asyncio.Event()
        self._tasks: set[asyncio.Task[None]] = set()

    def stop(self, drain_s: float) -> None:
        """停止领取新任务。到期仍未完成的任务交还队列，由其他进程从检查点继续。

        Args:
            drain_s: 等待正在执行的任务自然完成的时间，单位秒。
        """
        self._stopping.set()
        asyncio.get_running_loop().call_later(drain_s, self._interrupted.set)

    async def run(self) -> None:
        """持续领取并执行，直到 `stop` 被调用且全部任务已交还。"""
        with self.services.signals.subscribe("runs") as ready:
            while not self._stopping.is_set():
                if len(self._tasks) >= self.slots:
                    await asyncio.wait(self._tasks, return_when=asyncio.FIRST_COMPLETED)
                    continue
                if not await self._claim():
                    await wait(ready, _IDLE_S)
        await asyncio.gather(*self._tasks)

    async def _claim(self) -> bool:
        """领取一个任务并在后台执行。

        Returns:
            是否领到任务。数据库暂时不可用时视为没有领到。
        """
        try:
            lease = await self.services.runs.claim(self.name, self._releases, self.lease_s)
            if lease is None:
                await self.services.runs.wake_timers()
                return False
        except psycopg.OperationalError:
            _log.warning("领取任务失败，稍后重试")
            return False
        task = asyncio.create_task(self._hold(lease))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    async def _hold(self, lease: Lease) -> None:
        """执行一个任务直到写回结果或失去执行权。

        Args:
            lease: 执行权。
        """
        try:
            with bind_log_context(tenant_id=lease.tenant_id, run_id=lease.run_id):
                record = await self.services.runs.load(lease)
                await Attempt(self, lease, record).run()
        except LeaseLostError:
            _log.warning("任务 %s 的执行权已失效，放弃本次执行", lease.run_id)
        except Exception as error:
            # 结果没有写入。租约到期后由其他进程接手。
            log_failure(f"任务 {lease.run_id}", error)

    async def supervise(self, work: asyncio.Task[Any], scope: RunScope) -> Stopped | None:
        """在任务执行期间续租，并响应取消与退出。

        Args:
            work: 正在执行的任务。
            scope: 运行接口，提供需要保存的内核数据。

        Returns:
            中止原因；正常结束为 None。
        """
        lease = scope.require_tenure("续租").lease
        with self.services.signals.subscribe(f"cancel:{lease.run_id}") as cancelling:
            interrupted = asyncio.create_task(self._interrupted.wait())
            cancelled = asyncio.create_task(cancelling.wait())
            try:
                reason = await self._watch(work, interrupted, cancelled, scope)
            finally:
                interrupted.cancel()
                cancelled.cancel()
        if reason is not None:
            work.cancel()
            await asyncio.wait({work})
        return reason

    async def _watch(
        self,
        work: asyncio.Task[Any],
        interrupted: asyncio.Task[Any],
        cancelled: asyncio.Task[Any],
        scope: RunScope,
    ) -> Stopped | None:
        """周期续租，直到任务结束或需要中止。

        Args:
            work: 正在执行的任务。
            interrupted: 进程退出时完成。
            cancelled: 收到取消通知时完成。通知可能丢失，因此以续租的结果为准。
            scope: 运行接口。

        Returns:
            中止原因；正常结束为 None。
        """
        lease = scope.require_tenure("续租").lease
        valid_until = time.monotonic() + self.lease_s
        watched = {work, interrupted, cancelled}
        while True:
            await asyncio.wait(
                watched, timeout=self.lease_s / 3, return_when=asyncio.FIRST_COMPLETED
            )
            if work.done():
                return None
            if interrupted.done():
                return Stopped.SHUTDOWN
            if cancelled.done():
                watched.discard(cancelled)
            asked_at = time.monotonic()
            try:
                if await self.services.runs.renew(lease, self.lease_s, scope.carried()):
                    return Stopped.CANCELLED
                valid_until = asked_at + self.lease_s
            except LeaseLostError:
                return Stopped.LEASE_LOST
            except psycopg.OperationalError:
                if time.monotonic() >= valid_until:
                    return Stopped.LEASE_LOST


class Attempt:
    """一个任务的一次执行。

    Attributes:
        worker: 所属执行者。
        lease: 执行权。
        record: 任务内容。
        carried: 需要跨执行保存的内核数据。
    """

    def __init__(self, worker: Worker, lease: Lease, record: RunRecord) -> None:
        """准备执行。

        Args:
            worker: 所属执行者。
            lease: 执行权。
            record: 任务内容。
        """
        self.worker = worker
        self.lease = lease
        self.record = record
        self.runs = worker.services.runs
        self.events = EventBuffer(self.runs, lease)
        self.carried: dict[str, Any] = record.carried

    async def run(self) -> None:
        """执行业务入口并写回结果。

        Raises:
            LeaseLostError: 执行权已失效，没有写入结果。
        """
        services, record = self.worker.services, self.record
        try:
            instance = services.directory.find(self.lease.tenant_id, record.instance_id)
        except AgentWeftError:
            # 配置错误不应让任务失败，留在队列中等待修复。
            _log.error(
                "应用实例 %s 不可用，任务 %s 稍后重试", record.instance_id, self.lease.run_id
            )
            await self.runs.requeue(self.lease, _MISCONFIGURED_S, self.carried)
            return
        meter = Meter(instance.application.budget, self.carried.get("usage"))
        caller = Caller(record.principal, instance, meter, self.lease.run_id)
        scope = RunScope(
            services=services,
            caller=caller,
            publisher=self.events,
            conversation=Conversation(services.sessions, caller, None),
            tenure=Tenure(self.lease, self.worker.lease_s, self.carried),
            pinned_skills=dict(self.carried.get("skills", {})),
        )
        work = asyncio.create_task(self._perform(scope))
        try:
            reason = await self.worker.supervise(work, scope)
            self.carried = scope.carried()
            if reason is Stopped.LEASE_LOST:
                raise LeaseLostError(str(self.lease.run_id))
            if reason is None or _completed(work):
                await self._settle(work)
            elif reason is Stopped.CANCELLED:
                await self._finish("cancelled")
            else:
                await self.events.flush()
                await self.runs.requeue(self.lease, 0.0, self.carried)
        finally:
            work.cancel()
            await self.events.close()

    async def _perform(self, scope: RunScope) -> JsonValue:
        """在原链路中执行业务入口。

        Args:
            scope: 运行接口。

        Returns:
            可存储的业务结果。
        """
        application = scope.caller.instance.application
        attributes: dict[str, str | int] = {
            "agentweft.run_id": str(self.lease.run_id),
            "agentweft.epoch": self.lease.epoch,
            "agentweft.instance": self.record.instance_id,
            "agentweft.tenant": self.lease.tenant_id,
        }
        with (
            continue_trace({"traceparent": self.record.trace_parent or ""}),
            scope.services.telemetry.span(Operation.RUN, application.name, attributes),
        ):
            await scope.services.access.require(self.record.principal, application.permission)
            return to_json(await execute(scope, parse_input(application, self.record.payload)))

    async def _settle(self, work: asyncio.Task[JsonValue]) -> None:
        """按执行结果写回数据库。

        Args:
            work: 已结束的执行。

        Raises:
            LeaseLostError: 执行权已失效。
        """
        try:
            output = work.result()
        except asyncio.CancelledError:
            await self._fail(
                AgentWeftError(ErrorCode.INTERNAL, "应用中断了自己", phase=Phase.RESULT)
            )
        except Parked as parked:
            await self.events.flush()
            self.carried.pop("failures", None)
            await self.runs.park(self.lease, parked.waits, self.carried)
        except AgentWeftError as error:
            await self._fail(error)
        else:
            await self._finish("succeeded", output)

    async def _fail(self, error: AgentWeftError) -> None:
        """重试或结束任务。

        Args:
            error: 失败原因。
        """
        failures = self.carried.get("failures", 0) + 1
        if not error.retryable or failures > MAX_FAILURES:
            await self._finish("failed", error=describe(error))
            return
        self.carried["failures"] = failures
        await self.events.flush()
        delay_s = min(_BACKOFF_S * 2 ** (failures - 1), _MAX_BACKOFF_S)
        await self.runs.requeue(self.lease, max(delay_s, error.retry_after_s or 0.0), self.carried)

    async def _finish(
        self, state: str, output: JsonValue = None, error: Mapping[str, JsonValue] | None = None
    ) -> None:
        """写入终态。

        Args:
            state: 终态。
            output: 成功时的结果。
            error: 失败时的错误。
        """
        await self.events.flush()
        await self.runs.finish(self.lease, state, output, error, self.carried)


def _completed(work: asyncio.Task[JsonValue]) -> bool:
    """判断被中止的执行是否恰好已经得出结果。

    Args:
        work: 已结束的执行。

    Returns:
        已得到输出或进入等待为 True；中止引起的错误不算结果。
    """
    if work.cancelled():
        return False
    return work.exception() is None or isinstance(work.exception(), Parked)
