"""长任务执行过程中的异常：不能保存的结果、不响应取消的代码、任务积压与缓慢的下游。"""

import asyncio
import json
import secrets
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import pytest
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel

from agentweft.adapters.langgraph import FlowContext, run_flow, wait_until
from agentweft.contracts import (
    ActionState,
    ActionTicket,
    AgentWeftError,
    ErrorCode,
    EventKind,
    Phase,
    Run,
    RunTicket,
)
from agentweft.kernel import recording
from agentweft.storage.runs import RunStore
from agentweft.testing import Users
from tests.small import (
    Downstream,
    Dsn,
    Text,
    application,
    one_node,
    proposing,
    running,
    write_action,
)


# 可以含有数据库不能保存的内容。
class Reading(BaseModel):
    # 说明。
    note: str = ""
    # 数值。
    value: float = 0.0


@pytest.mark.parametrize(
    ("result", "where"),
    [(Reading(note="a\x00b"), "$.note"), (Reading(value=float("nan")), "$.value")],
)
def test_result_that_cannot_be_stored_fails_once_and_says_where(
    dsn: Dsn, result: Reading, where: str
) -> None:
    """结果不能保存时任务立即失败并指出位置，不会反复执行业务代码。"""
    calls = 0

    async def handler(run: Run, data: Text) -> Reading:
        """返回数据库不能保存的内容。"""
        nonlocal calls
        calls += 1
        return result

    async def scenario() -> None:
        """执行一次。"""
        async with running(dsn, application("bad", handler, output=Reading)) as stack:
            done = await stack.wait("alice", await stack.start("alice", "bad", {}), "failed")
            assert calls == 1
            assert where in done["error"]["message"]

    asyncio.run(scenario())


# 允许任何内容的输出。
class Loose(BaseModel):
    # 任意内容。
    value: Any


def test_result_that_is_not_json_fails_once(dsn: Dsn) -> None:
    """返回值不能转换成 JSON 时立即失败，不会等租约到期后反复执行业务代码。"""
    calls = 0

    async def handler(run: Run, data: Text) -> Loose:
        """在不限类型的字段中放入普通对象。"""
        nonlocal calls
        calls += 1
        return Loose(value=object())

    async def scenario() -> None:
        """执行一次。"""
        async with running(dsn, application("loose", handler, output=Loose)) as stack:
            run_id = await stack.start("alice", "loose", {})
            done = await stack.wait("alice", run_id, "failed", timeout_s=5)
            assert calls == 1
            assert "PydanticSerializationError" in done["error"]["message"]

    asyncio.run(scenario())


def test_error_text_that_cannot_be_stored_is_cleaned(dsn: Dsn) -> None:
    """错误说明含有数据库不能保存的字符时替换后保存，任务照常以失败结束。"""

    async def handler(run: Run, data: Text) -> Text:
        """抛出含有空字符与不完整字符的错误。"""
        raise AgentWeftError(ErrorCode.UPSTREAM_REJECTED, "a\x00b\ud800", phase=Phase.UPSTREAM)

    async def scenario() -> None:
        """执行一次。"""
        async with running(dsn, application("broken", handler)) as stack:
            run_id = await stack.start("alice", "broken", {})
            done = await stack.wait("alice", run_id, "failed", timeout_s=5)
            assert done["error"]["message"] == "a\ufffdb?"

    asyncio.run(scenario())


def _step(entries: Counter[int], index: int, failures: int) -> Any:
    """生成前几次执行都遇到可重试错误的节点。

    Args:
        entries: 各节点的执行次数。
        index: 节点编号。
        failures: 失败次数，用完后成功。

    Returns:
        节点函数。
    """

    async def work(state: Text) -> dict[str, str]:
        """失败次数用完后成功。"""
        entries[index] += 1
        if entries[index] <= failures:
            raise AgentWeftError(
                ErrorCode.UPSTREAM_TIMEOUT, "超时", phase=Phase.UPSTREAM, retryable=True
            )
        return {"text": str(index)}

    return work


@pytest.mark.parametrize(("nodes", "failures", "state"), [(7, 1, "succeeded"), (1, 9, "failed")])
def test_only_consecutive_failures_count(
    dsn: Dsn, monkeypatch: pytest.MonkeyPatch, nodes: int, failures: int, state: str
) -> None:
    """每一步偶尔失败一次的长任务能够完成；同一步连续失败超过 5 次才放弃。"""
    monkeypatch.setattr(recording, "_BACKOFF_S", 0.001)
    entries: Counter[int] = Counter()

    flow = StateGraph(Text, FlowContext)
    flow.add_sequence([(f"step{n}", _step(entries, n, failures)) for n in range(nodes)])
    flow.add_edge(START, "step0")

    async def handler(run: Run, data: Text) -> Text:
        """执行流程。"""
        return Text.model_validate(await run_flow(run, flow, data))

    async def scenario() -> None:
        """执行到结束。"""
        async with running(dsn, application("flow", handler)) as stack:
            await stack.wait("alice", await stack.start("alice", "flow", {}), state)

    asyncio.run(scenario())
    assert max(entries.values()) == (2 if state == "succeeded" else 6)


def test_failing_subflow_after_a_wait_is_given_up(
    dsn: Dsn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """恢复执行与子流程自己写入的检查点不算新进展，否则一直失败的任务会无限重试。"""
    monkeypatch.setattr(recording, "_BACKOFF_S", 0.001)
    entries: Counter[int] = Counter()
    child = StateGraph(Text, FlowContext)
    child.add_sequence([("fine", _step(entries, 0, 0)), ("broken", _step(entries, 1, 99))])
    child.add_edge(START, "fine")
    flow = StateGraph(Text, FlowContext)
    flow.add_node("nap", _nap)
    flow.add_node("child", child.compile())
    flow.add_edge(START, "nap")
    flow.add_edge("nap", "child")

    async def handler(run: Run, data: Text) -> Text:
        """执行流程。"""
        return Text.model_validate(await run_flow(run, flow, data))

    async def scenario() -> None:
        """执行到放弃为止。"""
        async with running(dsn, application("flow", handler)) as stack:
            await stack.wait("alice", await stack.start("alice", "flow", {}), "failed")

    asyncio.run(scenario())
    assert entries == {0: 1, 1: 6}


def test_oversized_business_key_is_the_callers_mistake(dsn: Dsn) -> None:
    """业务键过长时立即说明原因，不会当作数据库故障反复重试。"""
    action = write_action("write.v1")

    async def scenario() -> None:
        """提交一个无法建立索引的业务键。"""
        app = application("writer", proposing(action), actions=(action,))
        async with running(dsn, app, connectors=[(action, Downstream())]) as stack:
            run_id = await stack.start(
                "alice", "writer", {"text": f"write.v1 {secrets.token_hex(4_500)}"}
            )
            done = await stack.wait("alice", run_id, "failed", timeout_s=4)
            assert done["error"]["code"] == "invalid_input"
            assert "过大" in done["error"]["message"]

    asyncio.run(scenario())


def test_code_that_swallows_cancellation_cannot_hold_the_run(dsn: Dsn) -> None:
    """业务代码捕获取消信号后继续运行，任务仍按时取消，它之后的写入被拒绝。"""
    outcome: list[str] = []

    async def scenario() -> None:
        """取消之后放行业务代码。"""
        entered, released = asyncio.Event(), asyncio.Event()

        async def stubborn(run: Run, data: Text) -> Text:
            """忽略全部取消信号，直到测试放行。"""
            entered.set()
            while not released.is_set():
                try:
                    await released.wait()
                except asyncio.CancelledError:
                    continue
            try:
                for _ in range(60):
                    await run.publish(EventKind.PROGRESS, {"text": "迟到"})
            except Exception as error:
                outcome.append(type(error).__name__)
            return data

        async with (
            running(dsn, application("stubborn", stubborn), lease_s=1.0) as stack,
            stack.client("alice") as client,
        ):
            run_id = await stack.start("alice", "stubborn", {})
            await asyncio.wait_for(entered.wait(), 5)
            await client.post(f"/v1/runs/{run_id}/cancel")
            await stack.wait("alice", run_id, "cancelled", timeout_s=5)
            released.set()
            await asyncio.sleep(0.2)
            assert outcome == ["LeaseLostError"]

    asyncio.run(scenario())


def test_text_from_different_sources_is_not_merged(dsn: Dsn) -> None:
    """相邻的文字增量只有来源等其他内容相同时才合并，附带的字段不会丢失。"""

    async def talk(run: Run, data: Text) -> Text:
        """两个来源先后输出文字。"""
        for source, text in (("甲", "一"), ("甲", "二"), ("乙", "三")):
            await run.publish(EventKind.TEXT_DELTA, {"text": text, "source": source})
        return data

    async def scenario() -> None:
        """执行一次并读取事件。"""
        async with (
            running(dsn, application("talk", talk)) as stack,
            stack.client("alice") as client,
        ):
            run_id = await stack.start("alice", "talk", {})
            await stack.wait("alice", run_id)
            reply = await client.get(f"/v1/runs/{run_id}/events")
            events = [item for item in reply.text.split("\n\n") if "text.delta" in item]
            deltas = [json.loads(item.partition("data: ")[2].splitlines()[0]) for item in events]
            assert deltas == [{"text": "一二", "source": "甲"}, {"text": "三", "source": "乙"}]

    asyncio.run(scenario())


async def _nap(state: Text, runtime: Runtime[FlowContext]) -> dict[str, str]:
    """等待 0.5 秒。

    Args:
        state: 流程状态。
        runtime: 流程的运行环境。

    Returns:
        状态更新。
    """
    wait_until(runtime.context.run, datetime.now(UTC) + timedelta(seconds=0.5))
    return {"text": "醒了"}


@pytest.mark.parametrize("duty", ["wake_timers", "claim"])
def test_worker_keeps_working_after_an_unexpected_error(
    dsn: Dsn, monkeypatch: pytest.MonkeyPatch, duty: str
) -> None:
    """唤醒定时任务或领取时出现意外错误，下一个周期照常执行，不会从此停止。"""
    original, calls = getattr(RunStore, duty), 0

    async def flaky(*args: Any) -> Any:
        """第一次失败，之后正常。"""
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("意外错误")
        return await original(*args)

    async def scenario() -> None:
        """执行一个需要定时唤醒的任务。"""
        async with running(dsn, application("nap", one_node(_nap))) as stack:
            run_id = await stack.start("alice", "nap", {})
            assert (await stack.wait("alice", run_id))["output"] == {"text": "醒了"}

    monkeypatch.setattr(RunStore, duty, flaky)
    asyncio.run(scenario())


def test_timers_stay_punctual_when_every_slot_is_busy(dsn: Dsn) -> None:
    """全部名额都被占用时，到期的任务仍按时回到队列，不必等有空闲名额。"""

    async def scenario() -> None:
        """只留一个名额，并用另一个任务占住它。"""
        entered, released = asyncio.Event(), asyncio.Event()

        async def occupy(run: Run, data: Text) -> Text:
            """占住名额直到测试放行。"""
            entered.set()
            await released.wait()
            return data

        applications = application("nap", one_node(_nap)), application("occupy", occupy)
        async with running(dsn, *applications) as stack:
            stack.worker.slots = 1
            sleeping = await stack.start("alice", "nap", {})
            await stack.wait("alice", sleeping, "waiting")
            await stack.start("alice", "occupy", {})
            await asyncio.wait_for(entered.wait(), 5)
            await stack.wait("alice", sleeping, "queued", timeout_s=5)
            released.set()
            assert (await stack.wait("alice", sleeping))["output"] == {"text": "醒了"}

    asyncio.run(scenario())


def test_shared_action_is_visible_to_everyone_who_proposed_it(dsn: Dsn) -> None:
    """两个用户提出同一写入时共用一个动作，双方都能查看与读取回执；其他人不能。"""
    action = write_action("write.v1")

    async def read(run: Run, data: Text) -> Text:
        """用动作编号读取回执。"""
        ticket = ActionTicket(UUID(data.text), ActionState.APPROVED, created=False)
        return await run.receipt(action, ticket)

    async def follow(run: Run, data: Text) -> Text:
        """跟随指定的任务。"""
        events = [item async for item in run.follow(RunTicket(UUID(data.text), created=False), 5)]
        return Text(text=events[-1].kind)

    async def scenario() -> None:
        """alice 与 bob 先后提出，eve 只知道编号。"""
        applications = (
            application("writer", proposing(action), actions=(action,)),
            application("reader", read, actions=(action,)),
            application("follower", follow),
        )
        users = Users({name: {"demo"} for name in ("alice", "bob", "eve")})
        connectors = [(action, Downstream())]
        async with running(dsn, *applications, connectors=connectors, users=users) as stack:

            async def perform(user: str, instance: str, text: str) -> dict[str, Any]:
                """以某个用户的身份执行一个任务。"""
                run_id = await stack.start(user, instance, {"text": text})
                run = await stack.wait(user, run_id, "succeeded", "failed")
                return {"run_id": run_id, **run}

            first = await perform("alice", "writer", "write.v1 k")
            action_id = first["output"]["text"]
            assert (await perform("bob", "writer", "write.v1 k"))["output"]["text"] == action_id
            for user, status in (("alice", 200), ("bob", 200), ("eve", 404)):
                async with stack.client(user) as client:
                    seen = await client.get(f"/v1/actions/{action_id}")
                    while status == 200 and seen.json()["state"] != "succeeded":
                        await asyncio.sleep(0.05)
                        seen = await client.get(f"/v1/actions/{action_id}")
                    assert seen.status_code == status
            assert (await perform("bob", "reader", action_id))["output"] == {"text": "k"}
            assert (await perform("eve", "reader", action_id))["error"]["code"] == "not_found"
            followed = await perform("alice", "follower", first["run_id"])
            assert followed["output"] == {"text": "run.succeeded"}
            hidden = await perform("eve", "follower", first["run_id"])
            assert hidden["error"]["code"] == "not_found"

    asyncio.run(scenario())


def test_slow_downstream_does_not_block_other_writes(dsn: Dsn) -> None:
    """一种写动作的下游变慢并积压时，其他写动作仍能及时提交。"""
    slow, fast = write_action("slow.v1"), write_action("fast.v1")

    async def scenario() -> None:
        """先积压四个慢动作，再提交一个快动作。"""
        downstream, quick = Downstream(delay_s=3.0), Downstream()
        writer = application("writer", proposing(slow, fast), actions=(slow, fast))
        connectors: list[tuple[Any, Any]] = [(slow, downstream), (fast, quick)]
        async with running(dsn, writer, connectors=connectors) as stack:
            for index in range(4):
                await stack.wait(
                    "alice", await stack.start("alice", "writer", {"text": f"slow.v1 {index}"})
                )
            await asyncio.wait_for(downstream.received.wait(), 5)
            await stack.start("alice", "writer", {"text": "fast.v1 x"})
            await asyncio.wait_for(quick.received.wait(), 2)

    asyncio.run(scenario())
