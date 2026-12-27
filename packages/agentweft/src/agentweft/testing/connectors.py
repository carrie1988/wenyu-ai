"""写动作连接器的一致性检查。在联调环境运行，报告作为 `ConnectorCapability.evidence_ref` 的依据。"""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel

from agentweft.contracts import (
    Action,
    ActionConnector,
    CallContext,
    Principal,
    Recovery,
    Rejected,
)

# 等待延迟生效时，在声明的时间之外多等的时间，单位秒。
_SETTLE_MARGIN_S = 0.2


# 需要下游配合制造的情况。
class Situation(StrEnum):
    # 已经生效，但响应丢失。
    LOST_RESPONSE = "lost_response"
    # 先超时，过一段时间才生效。
    LATE_COMMIT = "late_commit"
    # 明确拒绝，没有生效。
    REJECTED = "rejected"
    # 限流或繁忙，没有生效。
    BUSY = "busy"
    # 已经生效，但返回内容不符合约定。
    INVALID_BODY = "invalid_body"


class Probe[In: BaseModel](Protocol):
    """连接器作者提供的测试手段。"""

    def sample(self) -> In:
        """生成一份全新的合法参数，每次调用代表不同的业务。

        Returns:
            写动作参数。
        """
        ...

    def altered(self, data: In) -> In:
        """改动一份参数的内容，仍然合法。

        Args:
            data: 原参数。

        Returns:
            内容不同的参数。
        """
        ...

    async def effects(self, data: In) -> int:
        """查询一份参数在下游实际生效了几次。不能使用连接器自己的查询。

        Args:
            data: 参数。

        Returns:
            生效次数。
        """
        ...

    async def arrange(self, situation: Situation) -> bool:
        """使下一次提交出现指定情况。

        Args:
            situation: 需要的情况。

        Returns:
            下游不能配合时为 False，对应检查记为未执行。
        """
        ...


# 一项检查的结论。
class CheckState(StrEnum):
    # 符合约定。
    PASSED = "passed"
    # 不符合约定。
    FAILED = "failed"
    # 不适用，或下游不能配合。
    SKIPPED = "skipped"


# 一项检查的结果。
class Check(BaseModel):
    # 检查内容。
    name: str
    # 结论。
    state: CheckState
    # 不通过或未执行的原因。
    detail: str = ""


# 一次检查的报告。
class ConnectorReport(BaseModel):
    # 写动作名称。
    operation: str
    # 环境名称。
    environment: str
    # 连接器声明的恢复手段。
    recovery: Recovery
    # 连接器声明的最长生效时间，单位秒。
    settle_s: float
    # 完成时刻。
    checked_at: datetime
    # 全部检查。
    checks: list[Check]

    @property
    def passed(self) -> bool:
        """没有不通过的检查。未执行的检查需要人工判断是否可以接受。"""
        return all(check.state is not CheckState.FAILED for check in self.checks)


class _Skip(Exception):
    """检查不适用。"""


class _Examiner[In: BaseModel, Receipt: BaseModel]:
    """对一个连接器逐项检查。

    Attributes:
        action: 写动作声明。
        connector: 被检查的连接器。
        probe: 测试手段。
        principal: 使用的主体。
    """

    def __init__(
        self,
        action: Action[In, Receipt],
        connector: ActionConnector[In, Receipt],
        probe: Probe[In],
        principal: Principal,
    ) -> None:
        """绑定被检查的对象。

        Args:
            action: 写动作声明。
            connector: 被检查的连接器。
            probe: 测试手段。
            principal: 使用的主体。
        """
        self.action = action
        self.connector = connector
        self.probe = probe
        self.principal = principal

    async def submit(self, key: str, data: In) -> Receipt:
        """提交一次，并按契约校验回执。

        Args:
            key: 幂等键。
            data: 参数。

        Returns:
            回执。
        """
        receipt: object = await self.connector.submit(self._context(), key, data)
        content = receipt.model_dump() if isinstance(receipt, BaseModel) else receipt
        return self.action.receipt.model_validate(content)

    async def recover(self, key: str, data: In) -> Receipt | None:
        """按声明的恢复手段确认结果。

        Args:
            key: 幂等键。
            data: 参数。

        Returns:
            回执；没有查到时为 None。
        """
        match self.connector.capability.recovery:
            case Recovery.IDEMPOTENT_KEY:
                return await self.submit(key, data)
            case Recovery.LOOKUP:
                return (await self.connector.lookup(self._context(), key, data)).receipt
            case Recovery.MANUAL:
                raise _Skip("声明为只能人工处理")

    def _context(self) -> CallContext:
        """创建调用上下文。

        Returns:
            时限等于声明值的上下文。
        """
        limit_s = self.connector.capability.timeout_s
        deadline = time.monotonic() + limit_s
        return CallContext(self.principal, "conformance", "conformance", None, None, deadline)

    async def require_situation(self, situation: Situation) -> None:
        """请下游配合，不能配合时跳过检查。

        Args:
            situation: 需要的情况。
        """
        if not await self.probe.arrange(situation):
            raise _Skip(f"下游不能制造 {situation.value}")

    def require_recovery(self, *allowed: Recovery) -> None:
        """只对指定的恢复手段执行检查。

        Args:
            allowed: 适用的恢复手段。
        """
        if self.connector.capability.recovery not in allowed:
            raise _Skip("与声明的恢复手段无关")

    async def expect_effects(self, data: In, count: int) -> None:
        """核对下游实际生效次数。

        Args:
            data: 参数。
            count: 期望次数。
        """
        actual = await self.probe.effects(data)
        _require(actual == count, f"实际生效 {actual} 次，应为 {count} 次")

    async def expect_uncertain(self, key: str, data: In) -> None:
        """提交一次，要求连接器报告失败且没有声称“明确拒绝”。

        Args:
            key: 幂等键。
            data: 参数。
        """
        try:
            await self.submit(key, data)
        except Rejected:
            _require(False, "结果不明时不得抛出 Rejected，否则会漏掉已生效的写入")
        except Exception:
            return
        _require(False, "下游没有正常返回，连接器却报告成功")

    async def submits_once(self) -> None:
        """正常提交生效一次，回执符合契约。"""
        data = self.probe.sample()
        await self.submit(_key(), data)
        await self.expect_effects(data, 1)

    async def repeats_safely(self) -> None:
        """同一个键重复提交，返回相同回执，不再生效。"""
        self.require_recovery(Recovery.IDEMPOTENT_KEY)
        key, data = _key(), self.probe.sample()
        first, second = await self.submit(key, data), await self.submit(key, data)
        _require(first == second, "两次回执不同")
        await self.expect_effects(data, 1)

    async def repeats_concurrently(self) -> None:
        """同一个键并发提交，只生效一次。"""
        self.require_recovery(Recovery.IDEMPOTENT_KEY)
        key, data = _key(), self.probe.sample()
        await asyncio.gather(*(self.submit(key, data) for _ in range(5)), return_exceptions=True)
        await self.expect_effects(data, 1)

    async def refuses_altered_content(self) -> None:
        """同一个键带有不同内容时，不产生新的写入。"""
        self.require_recovery(Recovery.IDEMPOTENT_KEY)
        key, data = _key(), self.probe.sample()
        await self.submit(key, data)
        altered = self.probe.altered(data)
        await asyncio.gather(self.submit(key, altered), return_exceptions=True)
        await self.expect_effects(altered, 0)

    async def recovers_lost_response(self) -> None:
        """已生效但响应丢失时，能够确认结果，不会重复写入。"""
        await self.require_situation(Situation.LOST_RESPONSE)
        key, data = _key(), self.probe.sample()
        await self.expect_uncertain(key, data)
        _require(await self.recover(key, data) is not None, "没有找回已生效的结果")
        await self.expect_effects(data, 1)

    async def settles_in_time(self) -> None:
        """延迟生效的写入，在声明的时间之后一定能够确认。"""
        await self.require_situation(Situation.LATE_COMMIT)
        key, data = _key(), self.probe.sample()
        await self.expect_uncertain(key, data)
        await asyncio.sleep(self.connector.capability.settle_s + _SETTLE_MARGIN_S)
        _require(await self.recover(key, data) is not None, "超过 settle_s 后仍查不到结果")
        await self.expect_effects(data, 1)

    async def reports_rejection(self) -> None:
        """下游明确拒绝时抛出 `Rejected`，且没有生效。"""
        await self.require_situation(Situation.REJECTED)
        data = self.probe.sample()
        try:
            await self.submit(_key(), data)
        except Rejected:
            await self.expect_effects(data, 0)
        else:
            _require(False, "下游拒绝后没有抛出 Rejected")

    async def treats_busy_as_temporary(self) -> None:
        """限流或繁忙不当作拒绝，否则动作会直接失败，不再重试。"""
        await self.require_situation(Situation.BUSY)
        await self.expect_uncertain(_key(), self.probe.sample())

    async def refuses_invalid_receipt(self) -> None:
        """返回内容不符合约定时不报告成功。"""
        await self.require_situation(Situation.INVALID_BODY)
        await self.expect_uncertain(_key(), self.probe.sample())

    async def finds_nothing_before_submit(self) -> None:
        """查询从未提交过的键，不能返回回执。"""
        self.require_recovery(Recovery.LOOKUP)
        _require(await self.recover(_key(), self.probe.sample()) is None, "返回了不存在的回执")


def _key() -> str:
    """生成幂等键。

    Returns:
        不重复的键，长度与执行器使用的一致。
    """
    return f"aw-{uuid.uuid4().hex}"


def _require(condition: bool, problem: str) -> None:
    """不满足时结束当前检查。

    Args:
        condition: 期望成立的条件。
        problem: 不成立时的说明。

    Raises:
        AssertionError: 条件不成立。
    """
    if not condition:
        raise AssertionError(problem)


async def _examine(name: str, check: Callable[[], Awaitable[None]]) -> Check:
    """执行一项检查。

    Args:
        name: 检查内容。
        check: 检查函数。

    Returns:
        检查结果。意外错误只记录类型，不写入可能包含正文的说明。
    """
    try:
        await check()
    except _Skip as reason:
        return Check(name=name, state=CheckState.SKIPPED, detail=str(reason))
    except AssertionError as problem:
        return Check(name=name, state=CheckState.FAILED, detail=str(problem))
    except Exception as error:
        return Check(name=name, state=CheckState.FAILED, detail=f"意外错误 {type(error).__name__}")
    return Check(name=name, state=CheckState.PASSED)


async def check_connector[In: BaseModel, Receipt: BaseModel](
    action: Action[In, Receipt],
    connector: ActionConnector[In, Receipt],
    probe: Probe[In],
    *,
    principal: Principal,
    environment: str,
) -> ConnectorReport:
    """逐项检查连接器。会产生真实写入，只能在允许写入的测试环境运行。

    Args:
        action: 写动作声明。
        connector: 连接器。
        probe: 测试手段。
        principal: 有权执行该动作的测试主体。
        environment: 环境名称，写入报告。

    Returns:
        报告。`passed` 为 True 且未执行项可以接受时，才能连接生产环境。
    """
    examiner = _Examiner(action, connector, probe, principal)
    checks = {
        "正常提交生效一次": examiner.submits_once,
        "同键重复提交不重复生效": examiner.repeats_safely,
        "同键并发提交只生效一次": examiner.repeats_concurrently,
        "同键异参不产生新写入": examiner.refuses_altered_content,
        "响应丢失后能确认结果": examiner.recovers_lost_response,
        "延迟生效在声明时间内可确认": examiner.settles_in_time,
        "明确拒绝且没有生效": examiner.reports_rejection,
        "繁忙不当作拒绝": examiner.treats_busy_as_temporary,
        "无效回执不当作成功": examiner.refuses_invalid_receipt,
        "未提交时查不到回执": examiner.finds_nothing_before_submit,
    }
    return ConnectorReport(
        operation=action.name,
        environment=environment,
        recovery=connector.capability.recovery,
        settle_s=connector.capability.settle_s,
        checked_at=datetime.now(UTC),
        checks=[await _examine(name, check) for name, check in checks.items()],
    )
