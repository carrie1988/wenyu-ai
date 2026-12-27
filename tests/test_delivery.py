"""写动作的提交与对账：回执丢失、延迟生效、撤权、停用与转人工。

每个用例都以下游实际生效的次数为准，而不只看框架自己记录的状态。
"""

import asyncio
import copy
import dataclasses
import os
import sys
import time
from collections.abc import Callable
from typing import Any

import pytest

from agentweft.contracts import Recovery
from agentweft.kernel.delivery import Patience
from agentweft.testing import Stack
from tests.notices import Notices, publish

# 由角色得出连接串的函数。
type Dsn = Callable[[str], str]


@pytest.fixture(autouse=True)
def quick_reconcile(monkeypatch: pytest.MonkeyPatch) -> None:
    """缩短对账间隔，使测试不必等待线上的间隔。

    Args:
        monkeypatch: 测试结束后恢复原值。
    """
    monkeypatch.setattr("agentweft.kernel.delivery._MIN_RECONCILE_S", 0.2)
    monkeypatch.setattr("agentweft.kernel.delivery._DEFER_S", 0.3)


async def action_until(stack: Stack, action_id: str, *states: str) -> dict[str, Any]:
    """等待写动作到达指定状态。

    Args:
        stack: 框架进程。
        action_id: 动作编号。
        states: 期望的状态。

    Returns:
        动作内容。
    """
    limit = time.monotonic() + 15
    async with stack.client("alice") as client:
        while True:
            action: dict[str, Any] = (await client.get(f"/v1/actions/{action_id}")).json()
            if action["state"] in states:
                return action
            assert time.monotonic() < limit, action
            await asyncio.sleep(0.05)


@pytest.mark.parametrize("recovery", [Recovery.IDEMPOTENT_KEY, Recovery.LOOKUP])
@pytest.mark.parametrize("fault", ["lost_response", "late_commit", "invalid_body"])
def test_uncertain_submission_is_confirmed_without_writing_twice(
    dsn: Dsn, fault: str, recovery: Recovery
) -> None:
    """已经生效但没有得到有效回执时，确认结果后任务继续，下游只写入一次。

    查询型下游在本用例中关闭幂等，重复提交一定会多写一条。
    """

    async def scenario() -> None:
        """第一次提交遇到故障。"""
        notices = Notices(recovery=recovery)
        await notices.behave(faults=[fault], keyed=recovery is Recovery.IDEMPOTENT_KEY)
        async with notices.stack(dsn) as stack:
            run_id, action_id = await publish(notices, stack)
            await stack.decide("bob", action_id)
            done = await stack.wait("alice", run_id)
            assert done["output"] == {"outcome": "published", "record_id": "R000001"}
            await asyncio.sleep(0.7)
            assert len(await notices.written()) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("recovery", [Recovery.IDEMPOTENT_KEY, Recovery.LOOKUP])
def test_submission_that_never_took_effect_is_sent_again(dsn: Dsn, recovery: Recovery) -> None:
    """确认没有生效后自动再次提交，最终写入一次。"""

    async def scenario() -> None:
        """第一次提交在下游丢失。"""
        notices = Notices(recovery=recovery)
        await notices.behave(faults=["dropped"], keyed=recovery is Recovery.IDEMPOTENT_KEY)
        async with notices.stack(dsn) as stack:
            run_id, action_id = await publish(notices, stack)
            await stack.decide("bob", action_id)
            assert (await stack.wait("alice", run_id))["output"]["outcome"] == "published"
            assert len(await notices.written()) == 1
            history = (await action_until(stack, action_id, "succeeded"))["history"]
            assert "unknown" in {entry["kind"] for entry in history}

    asyncio.run(scenario())


def test_unverifiable_downstream_goes_to_a_person(dsn: Dsn) -> None:
    """既不能查询也不认幂等键时不自动重发；运维人员写明依据后任务继续。"""

    async def scenario() -> None:
        """回执丢失后转人工，再由运维确认已生效。"""
        notices = Notices(recovery=Recovery.MANUAL)
        await notices.behave(faults=["lost_response"], keyed=False)
        async with notices.stack(dsn) as stack, stack.client("ops") as ops:
            run_id, action_id = await publish(notices, stack)
            await stack.decide("bob", action_id)
            await action_until(stack, action_id, "manual")
            assert len(await notices.written()) == 1
            path = f"/v1/actions/{action_id}/resolution"
            answer = {"receipt": {"record_id": "R000001"}, "evidence": "下游后台可见"}
            async with stack.client("alice") as alice:
                assert (await alice.post(path, json=answer)).status_code == 403
            wrong = {"receipt": {"other": 1}, "evidence": "格式不对"}
            assert (await ops.post(path, json=wrong)).status_code == 422
            assert (await ops.post(path, json=answer)).status_code == 204
            assert (await stack.wait("alice", run_id))["output"]["record_id"] == "R000001"

    asyncio.run(scenario())


def test_explicit_rejection_fails_without_retry(dsn: Dsn) -> None:
    """下游明确拒绝时动作失败，不重试，任务得到通知。"""

    async def scenario() -> None:
        """下游拒绝第一次提交。"""
        notices = Notices()
        await notices.behave(faults=["reject"])
        async with notices.stack(dsn) as stack:
            run_id, action_id = await publish(notices, stack)
            await stack.decide("bob", action_id)
            assert (await stack.wait("alice", run_id))["output"]["outcome"] == "not_executed"
            action = await action_until(stack, action_id, "failed")
            assert action["attempts"] == 1
            assert await notices.written() == []

    asyncio.run(scenario())


def test_permission_is_checked_again_before_submitting(dsn: Dsn) -> None:
    """等待审批期间发起人失去权限，批准后也不会写入。"""

    async def scenario() -> None:
        """提案后撤销权限，再批准。"""
        notices = Notices()
        async with notices.stack(dsn) as stack:
            run_id, action_id = await publish(notices, stack)
            notices.users.grants["alice"].discard("notice.publish")
            await stack.decide("bob", action_id)
            assert (await stack.wait("alice", run_id))["output"]["outcome"] == "not_executed"
            action = await action_until(stack, action_id, "failed")
            assert action["error"]["code"] == "forbidden"
            assert await notices.written() == []

    asyncio.run(scenario())


def test_revoked_permission_blocks_resending_but_not_the_verdict(dsn: Dsn) -> None:
    """首次提交结果不明之后撤权：不再重发，也不谎称没有生效，而是转人工。"""

    async def scenario() -> None:
        """回执丢失后立即撤权。"""
        notices = Notices()
        await notices.behave(faults=["lost_response"])
        async with notices.stack(dsn) as stack:
            _, action_id = await publish(notices, stack)
            await stack.decide("bob", action_id)
            await action_until(stack, action_id, "unknown")
            notices.users.grants["alice"].discard("notice.publish")
            action = await action_until(stack, action_id, "manual")
            assert action["error"]["code"] == "forbidden"
            assert len(await notices.written()) == 1

    asyncio.run(scenario())


def test_unavailable_permission_system_postpones_the_submission(dsn: Dsn) -> None:
    """提交前权限系统不可用时不放行也不判失败，恢复后继续提交，不多计提交次数。"""

    async def scenario() -> None:
        """批准之后权限系统报错，稍后恢复。"""
        notices = Notices()
        async with notices.stack(dsn) as stack:
            run_id, action_id = await publish(notices, stack)
            original = notices.users.permissions
            broken = asyncio.Event()

            async def permissions(principal: Any) -> frozenset[str]:
                """只对发起人报错，审批人不受影响。"""
                if principal.subject_id == "alice" and not broken.is_set():
                    raise ConnectionError("权限系统不可用")
                return await original(principal)

            notices.users.permissions = permissions  # type: ignore[method-assign]
            await stack.decide("bob", action_id)
            await asyncio.sleep(0.5)
            assert await notices.written() == []
            broken.set()
            assert (await stack.wait("alice", run_id))["output"]["outcome"] == "published"
            assert (await action_until(stack, action_id, "succeeded"))["attempts"] == 1

    asyncio.run(scenario())


async def _command(dsn: str, *arguments: str) -> None:
    """像运维人员一样执行一条框架命令。

    Args:
        dsn: 连接串。
        arguments: 命令与参数。
    """
    process = await asyncio.create_subprocess_exec(
        *(sys.executable, "-m", "agentweft", *arguments), env={**os.environ, "AGENTWEFT_DSN": dsn}
    )
    assert await process.wait() == 0


def test_disabled_operation_stops_submissions_until_enabled(dsn: Dsn) -> None:
    """用命令停用写动作后，已批准的动作不会提交；恢复后自动继续。"""

    async def scenario() -> None:
        """批准前停用，确认没有写入后恢复。"""
        notices = Notices()
        target = ("local", "operation", "notice.publish.v1")
        async with notices.stack(dsn) as stack:
            run_id, action_id = await publish(notices, stack)
            await _command(dsn("admin"), "disable", *target, "--by", "ops", "--reason", "演练")
            await stack.decide("bob", action_id)
            await asyncio.sleep(1.5)
            assert await notices.written() == []
            await _command(dsn("admin"), "enable", *target)
            assert (await stack.wait("alice", run_id))["output"]["outcome"] == "published"

    asyncio.run(scenario())


def test_endless_uncertainty_is_handed_to_a_person(dsn: Dsn) -> None:
    """超过自动处理期限仍不能确认时转人工，不会一直重试。"""

    async def scenario() -> None:
        """下游每次都超时。"""
        notices = Notices()
        await notices.behave(faults=["dropped"] * 50)
        async with notices.stack(dsn, patience=Patience(give_up_s=1.5)) as stack:
            _, action_id = await publish(notices, stack)
            await stack.decide("bob", action_id)
            await action_until(stack, action_id, "manual")
            assert await notices.written() == []

    asyncio.run(scenario())


def test_result_arriving_after_the_lease_expired_is_kept_as_evidence(dsn: Dsn) -> None:
    """执行器在提交途中失去执行权，由另一个执行器对账，下游仍只写入一次。"""

    async def scenario() -> None:
        """让提交耗时超过租约。"""
        notices = Notices()
        key = ("notice.publish.v1", "simulator")
        bound = notices.platform.catalog.connectors[key]
        original, original_capability = bound.connector.submit, bound.connector.capability

        async def slow(*arguments: Any) -> Any:
            """写入之后才变慢，此时租约已经过期。"""
            receipt = await original(*arguments)
            await asyncio.sleep(1.0)
            return receipt

        slow_connector: Any = copy.copy(bound.connector)
        slow_connector.capability = dataclasses.replace(original_capability, timeout_s=0.2)
        slow_connector.submit = slow
        notices.platform.catalog.connectors[key] = dataclasses.replace(
            bound, connector=slow_connector
        )
        async with notices.stack(dsn) as stack:
            _, action_id = await publish(notices, stack)
            await stack.decide("bob", action_id)
            await action_until(stack, action_id, "unknown")
            slow_connector.submit = original
            await action_until(stack, action_id, "succeeded")
            assert len(await notices.written()) == 1

    asyncio.run(scenario())
