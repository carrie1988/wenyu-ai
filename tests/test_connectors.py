"""连接器一致性检查：正确的连接器全部通过，常见的错误写法都能查出来。"""

import asyncio
import itertools
from typing import Any

import httpx2
import pytest

from agentweft.contracts import CallContext, Recovery
from agentweft.testing import ConnectorReport, Situation, Users, check_connector
from downstream_sim.app import create_app
from examples.notices.contracts import PUBLISH, Notice, Published
from examples.notices.platform import RecordConnector

# 检查所需的情况对应的模拟器故障。
FAULTS = {
    Situation.LOST_RESPONSE: "lost_response",
    Situation.LATE_COMMIT: "late_commit",
    Situation.REJECTED: "reject",
    Situation.BUSY: "busy",
    Situation.INVALID_BODY: "invalid_body",
}


class NoticeProbe:
    """用下游模拟器配合检查。

    Attributes:
        client: 指向模拟器的客户端。
        unsupported: 声称不能制造的情况。
    """

    def __init__(self, client: httpx2.AsyncClient, unsupported: set[Situation] | None = None):
        """绑定模拟器。

        Args:
            client: 指向模拟器的客户端。
            unsupported: 声称不能制造的情况。
        """
        self.client = client
        self.unsupported = unsupported or set()
        self._numbers = itertools.count()

    def sample(self) -> Notice:
        """生成一份新公告。

        Returns:
            公告。
        """
        return Notice(title=f"公告{next(self._numbers)}", body="内容")

    def altered(self, data: Notice) -> Notice:
        """改动正文。

        Args:
            data: 原公告。

        Returns:
            正文不同的公告。
        """
        return data.model_copy(update={"body": "改动后的内容"})

    async def effects(self, data: Notice) -> int:
        """统计实际生效次数。

        Args:
            data: 公告。

        Returns:
            内容相同的记录数。
        """
        records = (await self.client.get("/_sim/records")).json()
        return sum(record["content"] == data.model_dump() for record in records)

    async def arrange(self, situation: Situation) -> bool:
        """安排下一次提交的故障。

        Args:
            situation: 需要的情况。

        Returns:
            是否能够配合。
        """
        if situation in self.unsupported:
            return False
        await self.client.put("/_sim/behaviour", json={"faults": [FAULTS[situation]]})
        return True


class SwallowsErrors(RecordConnector):
    """错误写法：没有得到明确结果时也报告成功。"""

    async def submit(self, ctx: CallContext, idempotency_key: str, data: Notice) -> Published:
        """提交一次，忽略失败。

        Args:
            ctx: 调用上下文。
            idempotency_key: 幂等键。
            data: 公告。

        Returns:
            可能是编造的回执。
        """
        try:
            return await super().submit(ctx, idempotency_key, data)
        except Exception:
            return Published(record_id="unknown")


class NewKeyEveryTime(RecordConnector):
    """错误写法：没有使用框架给出的幂等键。"""

    async def submit(self, ctx: CallContext, idempotency_key: str, data: Notice) -> Published:
        """使用随机的键提交。

        Args:
            ctx: 调用上下文。
            idempotency_key: 被忽略的幂等键。
            data: 公告。

        Returns:
            下游回执。
        """
        self.count = getattr(self, "count", 0) + 1
        return await super().submit(ctx, f"{idempotency_key}-{self.count}", data)


def examine(
    connector_type: type[RecordConnector] = RecordConnector,
    recovery: Recovery = Recovery.IDEMPOTENT_KEY,
    *,
    keyed: bool = True,
    settle_s: float | None = None,
    unsupported: set[Situation] | None = None,
) -> ConnectorReport:
    """对全新的模拟器执行一次检查。

    Args:
        connector_type: 连接器类型。
        recovery: 声明的恢复手段。
        keyed: 下游是否认幂等键。
        settle_s: 声明的最长生效时间；None 表示不修改。
        unsupported: 下游不能制造的情况。

    Returns:
        报告。
    """

    async def scenario() -> ConnectorReport:
        """搭建模拟器并检查。"""
        transport = httpx2.ASGITransport(app=create_app())
        async with httpx2.AsyncClient(transport=transport, base_url="http://sim") as client:
            await client.put("/_sim/behaviour", json={"keyed": keyed})
            connector: Any = connector_type(client, recovery)
            if settle_s is not None:
                object.__setattr__(connector.capability, "settle_s", settle_s)
            return await check_connector(
                PUBLISH,
                connector,
                NoticeProbe(client, unsupported),
                principal=Users({}).principal("tester"),
                environment="simulator",
            )

    return asyncio.run(scenario())


def failures(report: ConnectorReport) -> set[str]:
    """列出不通过的检查。

    Args:
        report: 报告。

    Returns:
        检查名称。
    """
    return {check.name for check in report.checks if check.state == "failed"}


@pytest.mark.parametrize("recovery", [Recovery.IDEMPOTENT_KEY, Recovery.LOOKUP])
def test_example_connector_conforms(recovery: Recovery) -> None:
    """示例连接器在两种恢复手段下都符合约定。"""
    report = examine(recovery=recovery)
    assert failures(report) == set()
    assert report.passed


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"connector_type": SwallowsErrors}, "响应丢失后能确认结果"),
        ({"connector_type": SwallowsErrors}, "明确拒绝且没有生效"),
        ({"connector_type": SwallowsErrors}, "无效回执不当作成功"),
        ({"connector_type": NewKeyEveryTime}, "同键重复提交不重复生效"),
        # 声明认幂等键，但下游实际不认。
        ({"keyed": False}, "同键并发提交只生效一次"),
        # 声明的生效时间比实际短。
        ({"recovery": Recovery.LOOKUP, "settle_s": 0.0}, "延迟生效在声明时间内可确认"),
    ],
)
def test_common_mistakes_are_found(options: dict[str, Any], expected: str) -> None:
    """每种错误写法至少有对应的检查不通过。"""
    report = examine(**options)
    assert expected in failures(report)
    assert not report.passed


def test_unavailable_situations_are_reported_as_not_checked() -> None:
    """下游不能配合时如实记为未执行，不会显示为通过。"""
    report = examine(unsupported={Situation.LATE_COMMIT})
    states = {check.name: check.state for check in report.checks}
    assert states["延迟生效在声明时间内可确认"] == "skipped"
    assert report.passed
