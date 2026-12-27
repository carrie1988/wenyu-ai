"""写动作执行器：唯一会向下游提交写入的进程。负责领取、写回结论与周期清理。"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

import psycopg

from agentweft.kernel.catalog import BoundConnector
from agentweft.kernel.delivery import Delivery, Patience
from agentweft.kernel.logcontext import bind_log_context
from agentweft.kernel.services import Services
from agentweft.kernel.telemetry import continue_trace, log_failure
from agentweft.storage.actions import ActionRecord, Settlement
from agentweft.storage.runs import Lease
from agentweft.storage.signals import wait

# 本模块的日志。
_log = logging.getLogger(__name__)
# 没有动作时的查询间隔，单位秒。
_IDLE_S = 1.0
# 处理过期审批与失联执行者的周期，单位秒。
_SWEEP_S = 5.0
# 租约比下游时限多出的时间，留给写回结果，单位秒。
_LEASE_MARGIN_S = 30.0
# 默认的自动处理界限。
_DEFAULT_PATIENCE = Patience()


class Executor:
    """提交已批准的写动作，并核对结果不明的写动作。

    Attributes:
        services: 内核对象。
        name: 执行者名称，写入审计记录。
        environment: 目标环境，只处理这一环境的动作。
        slots: 同时处理的动作数，提交与对账各自计算。
    """

    def __init__(
        self,
        services: Services,
        name: str,
        environment: str,
        *,
        slots: int = 10,
        patience: Patience = _DEFAULT_PATIENCE,
    ) -> None:
        """创建执行器，不开始领取。

        Args:
            services: 内核对象。
            name: 执行者名称。
            environment: 目标环境。
            slots: 同时处理的动作数。
            patience: 自动处理的界限，超过后转人工。
        """
        self.services = services
        self.name = name
        self.environment = environment
        self.slots = slots
        self._delivery = Delivery(services, patience)
        self._connectors: dict[str, BoundConnector] = {
            operation: bound
            for (operation, target), bound in services.catalog.connectors.items()
            if target == environment
        }
        self._stopping = asyncio.Event()

    def stop(self) -> None:
        """停止领取新动作。已经发出的提交会等到有结果为止。"""
        self._stopping.set()

    async def run(self) -> None:
        """持续处理，直到 `stop` 被调用且已领取的动作全部结束。"""
        async with asyncio.TaskGroup() as group:
            for _ in range(self.slots):
                group.create_task(self._loop("dispatch", self._delivery.dispatch))
                group.create_task(self._loop("reconcile", self._delivery.reconcile))
            group.create_task(self._sweep())

    async def _loop(
        self, mode: str, handle: Callable[[ActionRecord, BoundConnector], Awaitable[Settlement]]
    ) -> None:
        """逐个领取并处理动作。

        Args:
            mode: `dispatch` 或 `reconcile`。
            handle: 处理函数。
        """
        with self.services.signals.subscribe("actions") as ready:
            while not self._stopping.is_set():
                try:
                    lease = await self._claim(mode)
                    if lease is None:
                        await wait(ready, _IDLE_S)
                        continue
                    await self._handle(lease, handle)
                except psycopg.OperationalError:
                    _log.warning("访问动作账本失败，稍后重试")
                    await asyncio.sleep(_IDLE_S)
                except Exception as error:
                    # 没有写回结论。租约到期后按结果不明重新对账，超过期限转人工。
                    log_failure("处理写动作", error)
                    await asyncio.sleep(_IDLE_S)

    async def _claim(self, mode: str) -> Lease | None:
        """领取一个动作。

        Args:
            mode: `dispatch` 或 `reconcile`。

        Returns:
            执行权；没有可处理的动作为 None。
        """
        if not self._connectors:
            return None
        longest = max(bound.connector.capability.timeout_s for bound in self._connectors.values())
        return await self.services.actions.claim(
            self.name, mode, list(self._connectors), self.environment, longest + _LEASE_MARGIN_S
        )

    async def _handle(
        self,
        lease: Lease,
        handle: Callable[[ActionRecord, BoundConnector], Awaitable[Settlement]],
    ) -> None:
        """处理一个动作并写回结论。

        Args:
            lease: 执行权，其中的编号是动作编号。
            handle: 处理函数。
        """
        record = await self.services.actions.get(lease.tenant_id, lease.run_id)
        assert record is not None  # noqa: S101 刚刚领取，必然存在
        with (
            bind_log_context(
                tenant_id=lease.tenant_id, run_id=record.run_id, action_id=record.action_id
            ),
            continue_trace({"traceparent": record.trace_parent or ""}),
        ):
            settlement = await handle(record, self._connectors[record.operation])
        if not await self.services.actions.settle(lease, self.name, settlement):
            _log.warning("动作 %s 的执行权已失效，结果只作为证据保留", record.action_id)

    async def _sweep(self) -> None:
        """周期处理过期审批与失联的执行者。"""
        while not self._stopping.is_set():
            try:
                await self.services.actions.sweep()
            except psycopg.OperationalError:
                _log.warning("清理动作失败，稍后重试")
            try:
                await asyncio.wait_for(self._stopping.wait(), _SWEEP_S)
            except TimeoutError:
                continue
