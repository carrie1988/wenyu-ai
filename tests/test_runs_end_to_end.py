"""长任务：审批、补充输入、取消、恢复、失租与停机。使用真实数据库和完整的框架进程。"""

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from tests.notices import DRAFT, Notices, publish

# 由角色得出连接串的函数。
type Dsn = Callable[[str], str]


def test_approved_notice_is_published_once(dsn: Dsn) -> None:
    """审批通过后写入一次，任务取得下游回执；同一请求键返回同一个任务。"""

    async def scenario() -> None:
        """提交、审批、完成，再重复提交。"""
        notices = Notices()
        async with notices.stack(dsn) as stack:
            notices.model.steps.append(DRAFT)
            topic = {"text": "通知消防演练"}
            run_id = await stack.start("alice", "notice-publishing", topic, key="request-0001")
            waiting = await stack.wait("alice", run_id, "waiting")
            assert await notices.written() == []
            await stack.decide("bob", waiting["waits"][0]["action_id"])
            done = await stack.wait("alice", run_id)
            assert done["state"] == "succeeded"
            assert done["output"] == {"outcome": "published", "record_id": "R000001"}
            assert len(await notices.written()) == 1
            again = await stack.start("alice", "notice-publishing", topic, key="request-0001")
            assert again == run_id
            assert len(notices.model.requests) == 1

    asyncio.run(scenario())


def test_rejected_notice_is_never_written(dsn: Dsn) -> None:
    """审批人拒绝后任务正常结束，下游没有收到请求。"""

    async def scenario() -> None:
        """提交后拒绝。"""
        notices = Notices()
        async with notices.stack(dsn) as stack:
            run_id, action_id = await publish(notices, stack)
            await stack.decide("bob", action_id, approve=False)
            assert (await stack.wait("alice", run_id))["output"]["outcome"] == "not_executed"
            assert await notices.written() == []

    asyncio.run(scenario())


def test_nobody_can_approve_without_the_role_or_with_other_content(dsn: Dsn) -> None:
    """没有审批角色看不到审批；带回的参数摘要不一致时拒绝。"""

    async def scenario() -> None:
        """由发起人尝试审批，再由审批人带错摘要。"""
        notices = Notices()
        async with notices.stack(dsn) as stack:
            _, action_id = await publish(notices, stack)
            with pytest.raises(AssertionError, match="审批列表"):
                await stack.decide("alice", action_id)
            async with stack.client("bob") as bob, stack.client("alice") as alice:
                approval = (await bob.get("/v1/approvals")).json()[0]
                path = f"/v1/approvals/{approval['approval_id']}/decision"
                right = {"approve": True, "params_digest": approval["params_digest"]}
                assert (await alice.post(path, json=right)).status_code == 404
                wrong = {"approve": True, "params_digest": "sha256:0"}
                assert (await bob.post(path, json=wrong)).status_code == 409
            assert await notices.written() == []

    asyncio.run(scenario())


def test_run_waits_for_input_and_validates_it(dsn: Dsn) -> None:
    """任务等待发起人确认；他人不能代答，格式错误被拒绝，重复回答返回冲突。"""

    async def scenario() -> None:
        """依次提交他人的、错误的、正确的和重复的回答。"""
        notices = Notices(DRAFT)
        async with (
            notices.stack(dsn) as stack,
            stack.client("alice") as alice,
            stack.client("bob") as bob,
        ):
            topic = {"text": "通知", "confirm": True}
            run_id = await stack.start("alice", "notice-publishing", topic)
            waiting = (await stack.wait("alice", run_id, "waiting"))["waits"][0]
            assert waiting["kind"] == "input"
            assert "消防演练" in waiting["detail"]["prompt"]
            path = f"/v1/runs/{run_id}/inputs/{waiting['wait_id']}"
            assert (await bob.post(path, json={"value": {"proceed": True}})).status_code == 404
            assert (await alice.post(path, json={"value": {"proceed": 3.5}})).status_code == 422
            assert (await alice.post(path, json={"value": {"proceed": False}})).status_code == 204
            assert (await alice.post(path, json={"value": {"proceed": True}})).status_code == 409
            assert (await stack.wait("alice", run_id))["output"]["outcome"] == "declined"

    asyncio.run(scenario())


def test_cancelling_a_waiting_run_also_cancels_its_proposal(dsn: Dsn) -> None:
    """取消等待审批的任务后，动作一并取消，之后不能再批准。"""

    async def scenario() -> None:
        """取消后核对任务、动作与下游。"""
        notices = Notices()
        async with notices.stack(dsn) as stack, stack.client("alice") as alice:
            run_id, action_id = await publish(notices, stack)
            assert (await alice.post(f"/v1/runs/{run_id}/cancel")).status_code == 200
            assert (await stack.wait("alice", run_id))["state"] == "cancelled"
            action = (await alice.get(f"/v1/actions/{action_id}")).json()
            assert action["state"] == "cancelled"
            assert (await alice.post(f"/v1/runs/{run_id}/cancel")).status_code == 409
            assert await notices.written() == []

    asyncio.run(scenario())


def test_cancelling_a_busy_run_stops_it(dsn: Dsn, monkeypatch: pytest.MonkeyPatch) -> None:
    """执行中的任务收到取消后很快停止，不等待模型返回。"""

    async def scenario() -> None:
        """让模型一直不返回，再取消。"""
        notices = Notices()
        entered = asyncio.Event()

        async def hang(_: Any) -> Any:
            """标记已进入，然后一直等待。"""
            entered.set()
            await asyncio.sleep(60)

        monkeypatch.setattr(notices.model, "complete", hang)
        async with notices.stack(dsn) as stack, stack.client("alice") as alice:
            run_id = await stack.start("alice", "notice-publishing", {"text": "通知"})
            await asyncio.wait_for(entered.wait(), 5)
            await alice.post(f"/v1/runs/{run_id}/cancel")
            assert (await stack.wait("alice", run_id, timeout_s=15))["state"] == "cancelled"

    asyncio.run(scenario())


def test_temporary_failures_are_retried_and_permanent_ones_are_not(
    dsn: Dsn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """可重试的失败重新排队后成功；不可重试的失败直接结束，并给出错误码。"""
    monkeypatch.setattr("agentweft.kernel.worker._BACKOFF_S", 0.05)

    async def scenario() -> None:
        """先让模型两次不可用，再让模型明确拒绝。"""
        busy = AgentWeftError(
            ErrorCode.UPSTREAM_UNAVAILABLE, "忙", phase=Phase.UPSTREAM, retryable=True
        )
        refused = AgentWeftError(ErrorCode.UPSTREAM_REJECTED, "拒绝", phase=Phase.UPSTREAM)
        notices = Notices(busy, busy, DRAFT, refused)
        async with notices.stack(dsn) as stack:
            run_id = await stack.start("alice", "notice-publishing", {"text": "一"})
            await stack.wait("alice", run_id, "waiting")
            run_id = await stack.start("alice", "notice-publishing", {"text": "二"})
            failed = await stack.wait("alice", run_id)
            assert failed["state"] == "failed"
            assert failed["error"]["code"] == "upstream_rejected"
            assert len(notices.model.requests) == 4

    asyncio.run(scenario())


def test_another_worker_resumes_after_shutdown_without_repeating_work(dsn: Dsn) -> None:
    """一套进程停止后，另一套进程从检查点继续；已完成的节点不重跑，写入仍只有一次。"""

    async def scenario() -> None:
        """第一套进程提交提案后停止，第二套进程完成审批与发布。"""
        notices = Notices()
        async with notices.stack(dsn) as first:
            run_id, action_id = await publish(notices, first)
        async with notices.stack(dsn) as second:
            await second.decide("bob", action_id)
            assert (await second.wait("alice", run_id))["output"]["record_id"] == "R000001"
        assert len(notices.model.requests) == 1
        assert len(await notices.written()) == 1

    asyncio.run(scenario())


def test_shutdown_in_the_middle_of_a_node_hands_the_run_over(
    dsn: Dsn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """停机时未完成的节点交还队列，由下一个进程重跑，不计为失败。"""

    async def scenario() -> None:
        """第一套进程卡在模型调用上时停止。"""
        notices = Notices()
        entered = asyncio.Event()
        original = notices.model.complete

        async def hang(_: Any) -> Any:
            """标记已进入，然后一直等待。"""
            entered.set()
            await asyncio.sleep(60)

        monkeypatch.setattr(notices.model, "complete", hang)
        async with notices.stack(dsn) as first:
            run_id = await first.start("alice", "notice-publishing", {"text": "通知"})
            await asyncio.wait_for(entered.wait(), 5)
        monkeypatch.setattr(notices.model, "complete", original)
        notices.model.steps.append(DRAFT)
        async with notices.stack(dsn) as second:
            waiting = await second.wait("alice", run_id, "waiting", timeout_s=10)
            assert waiting["usage"]["input_tokens"] == 10

    asyncio.run(scenario())


def test_repeated_business_intent_reuses_the_existing_action(dsn: Dsn) -> None:
    """两个任务提交同一公告，只有一个动作，都能得到同一份回执；内容不同则冲突。"""

    async def scenario() -> None:
        """第二个任务相同标题相同内容，第三个任务相同标题不同内容。"""
        notices = Notices()
        async with notices.stack(dsn) as stack:
            first, action_id = await publish(notices, stack)
            second, same_action = await publish(notices, stack)
            assert same_action == action_id
            await stack.decide("bob", action_id)
            outputs = [(await stack.wait("alice", run))["output"] for run in (first, second)]
            assert outputs[0] == outputs[1]
            assert len(await notices.written()) == 1
            notices.model.steps.append('{"title": "消防演练", "body": "换了内容"}')
            third = await stack.start("alice", "notice-publishing", {"text": "通知"})
            assert (await stack.wait("alice", third))["error"]["code"] == "conflict"

    asyncio.run(scenario())
