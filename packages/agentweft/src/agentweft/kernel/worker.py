"""长任务执行者：领取任务并交给 `Attempt` 执行，同时周期唤醒定时器到期的任务。"""

import asyncio
import logging

from agentweft.kernel.attempt import Attempt
from agentweft.kernel.claims import Claims
from agentweft.kernel.logcontext import bind_log_context
from agentweft.kernel.scope import Tenure
from agentweft.kernel.services import Services
from agentweft.kernel.telemetry import log_failure
from agentweft.kernel.upkeep import background, repeat
from agentweft.storage.database import persist
from agentweft.storage.errors import DatabaseUnavailableError, LeaseLostError
from agentweft.storage.runs import Lease
from agentweft.storage.signals import wait

# 本模块的日志。
_log = logging.getLogger(__name__)
# 没有任务时的查询间隔，也是定时等待的最大误差，单位秒。
_IDLE_S = 1.0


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
        self._claims = Claims(name)
        self._stopping = asyncio.Event()
        self._leaving = asyncio.Event()
        self._tasks: set[asyncio.Task[None]] = set()

    def stop(self, drain_s: float) -> None:
        """停止领取新任务。到期仍未完成的任务交还队列，由其他进程从检查点继续。

        Args:
            drain_s: 等待正在执行的任务自然完成的时间，单位秒。
        """
        self._stopping.set()
        asyncio.get_running_loop().call_later(drain_s, self._leaving.set)

    async def run(self) -> None:
        """持续领取并执行，直到 `stop` 被调用且全部任务已交还。"""
        # 唤醒定时任务与领取分开，任务积压时定时器仍然准时。
        async with background(repeat("唤醒定时任务", self.services.runs.wake_timers, _IDLE_S)):
            with self.services.signals.subscribe("runs") as ready:
                while not self._stopping.is_set():
                    if len(self._tasks) >= self.slots:
                        await asyncio.wait(self._tasks, return_when=asyncio.FIRST_COMPLETED)
                    elif not await self._claim():
                        await wait(ready, _IDLE_S)
            await asyncio.gather(*self._tasks)

    async def _claim(self) -> bool:
        """领取一个任务并在后台执行。

        Returns:
            是否领到任务。出错时为 False，下次先取回可能已经领到的任务，正在执行的任务不受影响。
        """
        asked_at = asyncio.get_running_loop().time()
        try:
            lease = await self._claims.ask(
                lambda claim, repeated: self.services.runs.claim(
                    claim, repeated, self._releases, self.lease_s
                )
            )
        except DatabaseUnavailableError:
            _log.warning("领取任务失败，稍后重试")
            return False
        except Exception as error:
            log_failure("领取任务", error)
            return False
        if lease is None:
            return False
        task = asyncio.create_task(self._hold(lease, asked_at + self.lease_s))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    async def _hold(self, lease: Lease, valid_until: float) -> None:
        """执行一个任务直到写回结果或失去执行权。

        Args:
            lease: 执行权。
            valid_until: 执行权的有效期，使用事件循环时钟。
        """
        try:
            with bind_log_context(tenant_id=lease.tenant_id, run_id=lease.target_id):
                record = await persist(lambda: self.services.runs.load(lease), valid_until)
                tenure = Tenure(lease, self.lease_s, record.carried, valid_until)
                await Attempt(self.services, record, tenure).run(self._leaving)
        except LeaseLostError:
            _log.warning("任务 %s 的执行权已失效，放弃本次执行", lease.target_id)
        except Exception as error:
            # 结果没有写入。租约到期后由其他进程接手。
            log_failure(f"任务 {lease.target_id}", error)
