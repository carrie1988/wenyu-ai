"""长任务的一次执行：运行业务入口，并按结果决定任务的去向。"""

import asyncio
import logging

from pydantic import JsonValue

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from agentweft.kernel.admission import parse_input
from agentweft.kernel.canonical import to_json
from agentweft.kernel.conversation import Conversation
from agentweft.kernel.errors import Parked
from agentweft.kernel.execution import execute
from agentweft.kernel.limits import Meter
from agentweft.kernel.publishing import EventBuffer
from agentweft.kernel.recording import Recorder
from agentweft.kernel.scope import RunScope, Tenure
from agentweft.kernel.services import Services
from agentweft.kernel.supervision import Stopped, supervise
from agentweft.kernel.telemetry import Operation, continue_trace, log_failure
from agentweft.kernel.tools import Caller
from agentweft.storage.documents import UnstorableError
from agentweft.storage.errors import LeaseLostError
from agentweft.storage.runs import RunRecord

# 本模块的日志。
_log = logging.getLogger(__name__)
# 应用实例配置有问题时，任务多久后重新排队，单位秒。
_MISCONFIGURED_S = 30.0


class Attempt:
    """一个任务的一次执行。

    Attributes:
        services: 内核对象。
        record: 任务内容。
        tenure: 执行权，以及需要跨执行保存的内核数据。
        events: 事件缓冲。
        recorder: 把结论写回数据库。
    """

    def __init__(self, services: Services, record: RunRecord, tenure: Tenure) -> None:
        """准备执行。

        Args:
            services: 内核对象。
            record: 任务内容。
            tenure: 执行权。
        """
        self.services = services
        self.record = record
        self.tenure = tenure
        self.events = EventBuffer(services.runs, tenure.lease, services.signals.announce)
        self.recorder = Recorder(services.runs, tenure, self.events)

    async def run(self, leaving: asyncio.Event) -> None:
        """执行业务入口并写回结果。

        Args:
            leaving: 进程需要立即退出时被设置，任务随即交还队列。

        Raises:
            LeaseLostError: 执行权已失效，没有写入结果。
        """
        record, lease = self.record, self.tenure.lease
        try:
            instance = self.services.directory.find(lease.tenant_id, record.instance_id)
        except AgentWeftError as error:
            # 配置错误不应让任务失败，留在队列中等待修复。
            _log.error("任务 %s 无法执行，稍后重试: %s", lease.target_id, error)
            await self.recorder.requeue(_MISCONFIGURED_S)
            return
        carried = self.tenure.carried
        meter = Meter(instance.application.budget, carried.get("usage"))
        caller = Caller(record.principal, instance, meter, lease.target_id)
        scope = RunScope(
            services=self.services,
            caller=caller,
            publisher=self.events,
            conversation=Conversation(self.services.sessions, caller, None),
            tenure=self.tenure,
            pinned_skills=dict(carried.get("skills", {})),
        )
        work = asyncio.create_task(self._perform(scope))
        try:
            reason = await supervise(work, scope, self.tenure, leaving)
            self.tenure.carried = scope.carried()
            await self._conclude(work, reason)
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
        application, lease = scope.caller.instance.application, self.tenure.lease
        attributes: dict[str, str | int] = {
            "agentweft.run_id": str(lease.target_id),
            "agentweft.epoch": lease.epoch,
            "agentweft.instance": self.record.instance_id,
            "agentweft.tenant": lease.tenant_id,
        }
        with (
            continue_trace({"traceparent": self.record.trace_parent or ""}),
            scope.services.telemetry.span(Operation.RUN, application.name, attributes),
        ):
            await scope.services.access.require(self.record.principal, application.permission)
            return to_json(await execute(scope, parse_input(application, self.record.payload)))

    async def _conclude(self, work: asyncio.Task[JsonValue], reason: Stopped | None) -> None:
        """按执行结果或中止原因写回数据库。

        Args:
            work: 业务代码。中止后仍不结束时没有结果。
            reason: 中止原因；自行结束为 None。

        Raises:
            LeaseLostError: 执行权已失效。
        """
        if reason is Stopped.LEASE_LOST:
            raise LeaseLostError(str(self.tenure.lease.target_id))
        if reason is None or _completed(work):
            try:
                await self._settle(work)
            except UnstorableError as error:
                message = f"应用的返回内容无法保存: {error}"
                await self.recorder.fail(
                    AgentWeftError(ErrorCode.INTERNAL, message, phase=Phase.RESULT)
                )
        elif reason is Stopped.CANCELLED:
            await self.recorder.finish("cancelled")
        else:
            await self.recorder.requeue(0.0)

    async def _settle(self, work: asyncio.Task[JsonValue]) -> None:
        """写回业务代码的结果。

        Args:
            work: 已结束的执行。
        """
        try:
            output = work.result()
        except Parked as parked:
            await self.recorder.park(parked.waits)
        except AgentWeftError as error:
            await self.recorder.fail(error)
        except LeaseLostError:
            raise
        except Exception as error:
            # 重跑也会得到同样的错误，例如返回值不能转换成 JSON，因此直接结束。
            log_failure(f"任务 {self.tenure.lease.target_id}", error)
            message = f"应用执行失败: {type(error).__name__}，详情见日志"
            await self.recorder.fail(
                AgentWeftError(ErrorCode.INTERNAL, message, phase=Phase.RESULT)
            )
        else:
            await self.recorder.finish("succeeded", output)


def _completed(work: asyncio.Task[JsonValue]) -> bool:
    """判断被中止的执行是否恰好已经得出结果。

    Args:
        work: 被中止的执行，可能仍未结束。

    Returns:
        已得到输出或进入等待为 True；中止引起的错误不算结果。
    """
    if not work.done() or work.cancelled():
        return False
    return work.exception() is None or isinstance(work.exception(), Parked)
