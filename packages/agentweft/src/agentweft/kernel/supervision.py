"""任务执行期间的看护：持续续租，并在取消、停机或失去执行权时中止业务代码。"""

import asyncio
import logging
from enum import StrEnum
from typing import Any

from agentweft.kernel.scope import RunScope, Tenure
from agentweft.storage.errors import DatabaseUnavailableError, LeaseLostError
from agentweft.storage.signals import wait

# 本模块的日志。
_log = logging.getLogger(__name__)
# 数据库不可用时再次续租的间隔，单位秒。
_RETRY_S = 1.0
# 向业务代码发出取消信号的次数，每次等待租约的四分之一。
_CANCEL_ATTEMPTS = 2


# 执行被中止的原因。
class Stopped(StrEnum):
    # 用户请求取消。
    CANCELLED = "cancelled"
    # 进程正在退出，任务交给其他 Worker。
    SHUTDOWN = "shutdown"
    # 执行权已失效，其他 Worker 可能已经接手。
    LEASE_LOST = "lease_lost"


async def supervise(
    work: asyncio.Task[Any], scope: RunScope, tenure: Tenure, leaving: asyncio.Event
) -> Stopped | None:
    """看护一次执行，直到它结束或必须中止。

    Args:
        work: 正在执行的业务代码。
        scope: 运行接口，提供续租时要保存的内核数据。
        tenure: 执行权，续租后更新有效期。
        leaving: 进程需要立即退出时被设置。

    Returns:
        中止原因；业务代码自行结束为 None。中止后业务代码可能恰好已有结果，由调用方判断。
    """
    keeping = asyncio.create_task(_keep_lease(scope, tenure))
    shutdown = asyncio.create_task(leaving.wait())
    try:
        # 数据库没有响应时续租可能一直不返回，因此有效期在这里单独计时。
        while tenure.remaining_s() > 0 and not (work.done() or keeping.done() or shutdown.done()):
            await asyncio.wait(
                {work, keeping, shutdown},
                timeout=tenure.remaining_s(),
                return_when=asyncio.FIRST_COMPLETED,
            )
        if work.done():
            return None
        if keeping.done():
            reason = keeping.result()
        else:
            reason = Stopped.SHUTDOWN if shutdown.done() else Stopped.LEASE_LOST
    finally:
        keeping.cancel()
        shutdown.cancel()
    await _interrupt(work, tenure)
    return reason


async def _keep_lease(scope: RunScope, tenure: Tenure) -> Stopped:
    """周期续租，直到用户取消或执行权失效。

    Args:
        scope: 运行接口。
        tenure: 执行权。

    Returns:
        必须中止的原因。
    """
    lease, interval_s = tenure.lease, tenure.lease_s / 3
    with scope.services.signals.subscribe(f"cancel:{lease.target_id}") as cancelling:
        while True:
            # 取消通知可能丢失，因此以续租的结果为准。
            await wait(cancelling, interval_s)
            asked_at = asyncio.get_running_loop().time()
            try:
                if await scope.services.runs.renew(lease, tenure.lease_s, scope.carried()):
                    return Stopped.CANCELLED
                tenure.valid_until = asked_at + tenure.lease_s
                interval_s = tenure.lease_s / 3
            except LeaseLostError:
                return Stopped.LEASE_LOST
            except DatabaseUnavailableError:
                interval_s = min(_RETRY_S, interval_s)


async def _interrupt(work: asyncio.Task[Any], tenure: Tenure) -> None:
    """中止业务代码并等它清理完。

    吞掉取消信号的代码不会一直等下去：任务照常写回结果，它之后对数据库的写入会被围栏拒绝。

    Args:
        work: 正在执行的业务代码。
        tenure: 执行权，等待时间不超过租约的一半，写回结果时仍然有效。
    """
    for _ in range(_CANCEL_ATTEMPTS):
        work.cancel()
        await asyncio.wait({work}, timeout=tenure.lease_s / 4)
        if work.done():
            return
    _log.error(
        "任务 %s 的业务代码不响应取消，已放弃等待。请检查是否捕获了 CancelledError 而没有重新抛出",
        tenure.lease.target_id,
    )
