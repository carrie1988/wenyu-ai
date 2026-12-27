"""写动作执行器：唯一会向下游提交写入的进程。负责领取、写回结论与周期清理。"""

import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from agentweft.kernel.catalog import BoundConnector
from agentweft.kernel.claims import Claims
from agentweft.kernel.delivery import Delivery, Patience
from agentweft.kernel.logcontext import bind_log_context
from agentweft.kernel.services import Services
from agentweft.kernel.telemetry import continue_trace, log_failure
from agentweft.kernel.upkeep import background, repeat
from agentweft.storage.actions import ActionRecord, ClaimMode, Settlement
from agentweft.storage.database import persist
from agentweft.storage.errors import DatabaseUnavailableError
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


@dataclass(slots=True)
class Lane:
    """一类处理：提交或对账，各有自己的名额。

    Attributes:
        mode: 领取方式。
        handle: 处理函数，参数为动作、连接器与执行权的有效期。
        busy: 每种写动作正在占用的名额。
        claiming: 保证逐个领取。
        claims: 领取记录。
    """

    mode: ClaimMode
    handle: Callable[[ActionRecord, BoundConnector, float], Awaitable[Settlement]]
    claims: Claims
    busy: Counter[str] = field(default_factory=Counter)
    claiming: asyncio.Lock = field(default_factory=asyncio.Lock)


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
        sweeping = repeat("清理过期审批与失联动作", self.services.actions.sweep, _SWEEP_S)
        async with background(sweeping), asyncio.TaskGroup() as group:
            for lane in (
                Lane("dispatch", self._delivery.dispatch, Claims(self.name)),
                Lane("reconcile", self._delivery.reconcile, Claims(self.name)),
            ):
                for _ in range(self.slots):
                    group.create_task(self._loop(lane))

    async def _loop(self, lane: Lane) -> None:
        """逐个领取并处理动作。

        Args:
            lane: 提交或对账。
        """
        with self.services.signals.subscribe("actions") as ready:
            while not self._stopping.is_set():
                try:
                    if not await self._handle_next(lane):
                        await wait(ready, _IDLE_S)
                except DatabaseUnavailableError:
                    _log.warning("访问动作账本失败，稍后重试")
                    await asyncio.sleep(_IDLE_S)
                except Exception as error:
                    # 没有写回结论。租约到期后按结果不明重新对账，超过期限转人工。
                    log_failure("处理写动作", error)
                    await asyncio.sleep(_IDLE_S)

    async def _handle_next(self, lane: Lane) -> bool:
        """领取并处理一个动作。

        Args:
            lane: 提交或对账。

        Returns:
            是否领到动作。
        """
        # 逐个领取，各名额才能看到彼此刚刚占用的写动作。
        async with lane.claiming:
            operations = self._claimable(lane)
            if not operations:
                return False
            longest_s = max(
                self._connectors[name].connector.capability.timeout_s for name in operations
            )
            lease_s = longest_s + _LEASE_MARGIN_S
            valid_until = asyncio.get_running_loop().time() + lease_s
            lease = await lane.claims.ask(
                lambda claim, repeated: self.services.actions.claim(
                    claim, repeated, lane.mode, operations, self.environment, lease_s
                )
            )
            if lease is None:
                return False
            tenant_id, action_id = lease.tenant_id, lease.target_id
            record = await persist(
                lambda: self.services.actions.get(tenant_id, action_id), valid_until
            )
            assert record is not None  # noqa: S101 刚刚领取，必然存在
            lane.busy[record.operation] += 1
        try:
            await self._handle(lane, lease, record, valid_until)
        finally:
            lane.busy[record.operation] -= 1
        return True

    def _claimable(self, lane: Lane) -> list[str]:
        """找出还可以领取的写动作。

        有多种写动作时，每一种最多占用一半名额，下游缓慢的那一种不会让其他写入一起等待。

        Args:
            lane: 提交或对账。

        Returns:
            写动作名称。
        """
        share = self.slots if len(self._connectors) == 1 else max(1, self.slots // 2)
        return [name for name in self._connectors if lane.busy[name] < share]

    async def _handle(
        self, lane: Lane, lease: Lease, record: ActionRecord, valid_until: float
    ) -> None:
        """处理一个动作并写回结论。

        Args:
            lane: 提交或对账。
            lease: 执行权。
            record: 动作内容。
            valid_until: 执行权的有效期，使用事件循环时钟。
        """
        with (
            bind_log_context(
                tenant_id=lease.tenant_id, run_id=record.run_id, action_id=record.action_id
            ),
            continue_trace({"traceparent": record.trace_parent or ""}),
        ):
            settlement = await lane.handle(record, self._connectors[record.operation], valid_until)
        accepted = await persist(
            lambda: self.services.actions.settle(lease, self.name, settlement), valid_until
        )
        if not accepted:
            _log.warning("动作 %s 的执行权已失效，结果只作为证据保留", record.action_id)
