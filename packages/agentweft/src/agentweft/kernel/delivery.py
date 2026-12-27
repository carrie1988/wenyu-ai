"""写动作的提交与对账。

三条规则保证不重复写入：请求可能已经发出时，结果一律先视为不明，再通过对账确认；
只有确认没有生效，或下游认幂等键时，才会再次提交；
提交之前确认执行权足够用完下游时限，否则其他执行器可能同时在提交。
"""

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from agentweft.contracts import (
    AgentWeftError,
    CallContext,
    ErrorCode,
    LookupResult,
    Recovery,
    Rejected,
)
from agentweft.kernel.canonical import to_json
from agentweft.kernel.catalog import BoundConnector
from agentweft.kernel.errors import describe
from agentweft.kernel.services import Services
from agentweft.kernel.telemetry import Operation, current_trace_parent, log_failure
from agentweft.storage.actions import ActionRecord, Settlement
from agentweft.storage.documents import encode

# 没有发出请求时的重试间隔，单位秒。
_DEFER_S = 10.0
# 对账间隔的下限与上限，单位秒。间隔随结果不明的时长增加。
_MIN_RECONCILE_S, _MAX_RECONCILE_S = 5.0, 600.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Patience:
    """自动处理的界限，超过后转人工。

    Attributes:
        give_up_s: 结果不明的最长时间，单位秒。
        max_submits: 同一动作最多提交的次数。
    """

    give_up_s: float = 3600.0
    max_submits: int = 3


class Delivery:
    """处理一个已领取的写动作，得出结论但不写回数据库。

    Attributes:
        services: 内核对象。
        patience: 自动处理的界限。
    """

    def __init__(self, services: Services, patience: Patience) -> None:
        """绑定依赖。

        Args:
            services: 内核对象。
            patience: 自动处理的界限。
        """
        self.services = services
        self.patience = patience

    async def dispatch(
        self, record: ActionRecord, bound: BoundConnector, valid_until: float
    ) -> Settlement:
        """重新检查权限后提交。

        Args:
            record: 动作内容。
            bound: 写动作与连接器。
            valid_until: 执行权的有效期，使用事件循环时钟。

        Returns:
            结论。没有发出请求时不会得出“结果不明”。
        """
        try:
            await self.services.access.require(
                record.principal, bound.action.permission, fresh=True
            )
            data = bound.action.input.model_validate(record.params)
        except AgentWeftError as error:
            if error.code is ErrorCode.FORBIDDEN:
                return Settlement(outcome="failed", error=describe(error))
            return Settlement(outcome="deferred", error=describe(error), delay_s=_DEFER_S)
        except ValidationError:
            return Settlement(outcome="failed", error={"code": ErrorCode.INVALID_INPUT.value})
        remaining_s = valid_until - asyncio.get_running_loop().time()
        if remaining_s < bound.connector.capability.timeout_s:
            return Settlement(outcome="deferred", error={"code": "lease_too_short"})
        return await self._submit(record, bound, data)

    async def _submit(
        self, record: ActionRecord, bound: BoundConnector, data: BaseModel
    ) -> Settlement:
        """向下游提交一次。

        Args:
            record: 动作内容。
            bound: 写动作与连接器。
            data: 已批准的参数。

        Returns:
            结论。只有连接器明确表示拒绝时才算失败，其他错误一律为结果不明。
        """
        capability = bound.connector.capability
        try:
            with self.services.telemetry.span(
                Operation.SUBMIT, record.operation, _attributes(record)
            ):
                context = _context(record, capability.timeout_s)
                async with asyncio.timeout(capability.timeout_s):
                    receipt = await bound.connector.submit(context, _key(record), data)
                return Settlement(outcome="succeeded", receipt=_receipt(bound, receipt))
        except Rejected as error:
            return Settlement(outcome="failed", error=describe(error))
        except Exception as error:
            return Settlement(
                outcome="unknown",
                error=_reason(record.operation, error),
                delay_s=min(max(capability.settle_s, 1.0), _MIN_RECONCILE_S),
            )

    async def reconcile(
        self, record: ActionRecord, bound: BoundConnector, valid_until: float
    ) -> Settlement:
        """确认一次结果不明的提交是否已经生效。

        Args:
            record: 动作内容。
            bound: 写动作与连接器。
            valid_until: 执行权的有效期，未使用：查询和带幂等键的重发可以安全地重复。

        Returns:
            结论。
        """
        tenant_id = record.principal.tenant_id
        unknown_s = await self.services.actions.unknown_for_s(tenant_id, record.action_id)
        capability = bound.connector.capability
        if capability.recovery is Recovery.MANUAL or unknown_s > self.patience.give_up_s:
            return Settlement(outcome="manual", error={"code": "outcome_unknown"})
        retry_s = min(max(unknown_s / 2, _MIN_RECONCILE_S), _MAX_RECONCILE_S)
        data = bound.action.input.model_validate(record.params)
        if capability.recovery is Recovery.IDEMPOTENT_KEY:
            return await self._resubmit(record, bound, data, retry_s)
        try:
            result = await self._lookup(record, bound, data)
            if result.receipt is not None:
                return Settlement(outcome="succeeded", receipt=_receipt(bound, result.receipt))
        except Exception as error:
            # 查询失败的原因写入动作记录，否则运维只能看到“结果不明”。
            reason = _reason(record.operation, error)
            return Settlement(outcome="unknown", error=reason, delay_s=retry_s)
        if not result.conclusive or unknown_s <= capability.settle_s:
            return Settlement(outcome="unknown", error={"code": "outcome_unknown"}, delay_s=retry_s)
        if record.attempts >= self.patience.max_submits:
            return Settlement(outcome="manual", error={"code": "too_many_submits"})
        return Settlement(outcome="resubmit")

    async def _resubmit(
        self, record: ActionRecord, bound: BoundConnector, data: BaseModel, retry_s: float
    ) -> Settlement:
        """用同一个幂等键再次提交。首次提交可能已经生效，因此期间状态保持为结果不明。

        Args:
            record: 动作内容。
            bound: 写动作与连接器。
            data: 已批准的参数。
            retry_s: 仍不能确认时的下次对账间隔，单位秒。

        Returns:
            结论。
        """
        principal = record.principal
        try:
            self.services.directory.require_enabled(
                principal.tenant_id, "operation", record.operation
            )
            await self.services.access.require(principal, bound.action.permission, fresh=True)
        except AgentWeftError as error:
            # 不允许再次提交，但也不能断定首次提交没有生效。
            return Settlement(
                outcome="manual" if error.code is ErrorCode.FORBIDDEN else "unknown",
                error=describe(error),
                delay_s=retry_s,
            )
        settled = await self._submit(record, bound, data)
        if settled.outcome == "unknown":
            return Settlement(outcome="unknown", error=settled.error, delay_s=retry_s)
        return settled

    async def _lookup(
        self, record: ActionRecord, bound: BoundConnector, data: BaseModel
    ) -> LookupResult[Any]:
        """向下游查询结果。

        Args:
            record: 动作内容。
            bound: 写动作与连接器。
            data: 已批准的参数。

        Returns:
            查询结果。
        """
        timeout_s = bound.connector.capability.timeout_s
        with self.services.telemetry.span(
            Operation.RECONCILE, record.operation, _attributes(record)
        ):
            async with asyncio.timeout(timeout_s):
                return await bound.connector.lookup(_context(record, timeout_s), _key(record), data)


def _key(record: ActionRecord) -> str:
    """得出下游幂等键。重发时保持不变。

    Args:
        record: 动作内容。

    Returns:
        由动作编号组成的键。
    """
    return f"aw-{record.action_id.hex}"


def _context(record: ActionRecord, timeout_s: float) -> CallContext:
    """创建提交或查询时的上下文。

    Args:
        record: 动作内容。
        timeout_s: 时限，单位秒。

    Returns:
        代表原发起人的上下文。
    """
    return CallContext(
        principal=record.principal,
        instance_id=record.instance_id,
        node="executor",
        run_id=record.run_id,
        trace_parent=current_trace_parent(),
        deadline_monotonic_s=time.monotonic() + timeout_s,
    )


def _attributes(record: ActionRecord) -> dict[str, str | int]:
    """生成链路属性。

    Args:
        record: 动作内容。

    Returns:
        动作编号、所属任务与提交次数。
    """
    return {
        "agentweft.action_id": str(record.action_id),
        "agentweft.run_id": str(record.run_id or ""),
        "agentweft.attempt": record.attempts,
    }


def _receipt(bound: BoundConnector, value: object) -> Any:
    """校验回执并转换成可存储的内容。

    Args:
        bound: 写动作与连接器。
        value: 连接器返回的内容。

    Returns:
        JSON 值。

    Raises:
        ValidationError: 不符合回执契约。
        UnstorableError: 含有数据库不能保存的值。在这里发现，才能写回带有原因的结论。
    """
    model = bound.action.receipt
    content = value.model_dump() if isinstance(value, BaseModel) else value
    receipt = to_json(model.model_validate(content))
    encode(receipt)
    return receipt


def _reason(operation: str, error: Exception) -> dict[str, Any]:
    """描述结果不明的原因。

    Args:
        operation: 写动作名称。
        error: 连接器抛出的错误。

    Returns:
        错误码与说明；意外错误只记录类型。
    """
    if isinstance(error, AgentWeftError):
        return describe(error)
    if not isinstance(error, TimeoutError):
        log_failure(f"写动作 {operation}", error)
    return {"code": "outcome_unknown", "message": type(error).__name__}
