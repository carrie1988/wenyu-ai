"""执行计划：各组别配对交错，限制并发，每次执行立即保存，中断后可以继续。"""

import asyncio
import time
from collections import defaultdict
from datetime import UTC, datetime

from agentweft_eval.dataset import Case
from agentweft_eval.evidence import Evidence
from agentweft_eval.plan import Plan, Slot
from agentweft_eval.suite import Suite
from agentweft_eval.targets import Target, Unreachable
from agentweft_eval.trials import Answer, Response, Trial


async def run(suite: Suite, evidence: Evidence) -> int:
    """执行还没有完成的位置。

    已有结果的位置不会重跑，包括失败和超时的，避免反复执行直到得到想要的结果；
    只有没有连上被测系统的位置可以重跑。

    Args:
        suite: 评测声明，必须与冻结时一致。
        evidence: 证据目录，已冻结计划。

    Returns:
        本次执行的次数。
    """
    plan = evidence.plan()
    suite.require_unchanged(plan)
    targets = {arm.arm_id: arm.target for arm in suite.arms()}
    cases = {case.item_id: case for case in suite.cases()}
    pending: dict[tuple[str, int], list[Slot]] = defaultdict(list)
    for slot in plan.slots():
        if evidence.trial(plan, slot).status in ("missing", "infra_error"):
            pending[slot.item_id, slot.attempt].append(slot)
    gate = asyncio.Semaphore(suite.concurrency)

    async def perform(slots: list[Slot]) -> None:
        """依次执行同一用例的各个组别，使它们处于相近的环境。"""
        async with gate:
            for slot in slots:
                case = cases[slot.item_id]
                trial, answer = await _attempt(
                    plan, slot, targets[slot.arm_id], case, suite.timeout_s
                )
                evidence.save(trial, answer)

    async with asyncio.TaskGroup() as group:
        for slots in pending.values():
            group.create_task(perform(slots))
    return sum(map(len, pending.values()))


async def _attempt(
    plan: Plan, slot: Slot, target: Target, case: Case, timeout_s: float
) -> tuple[Trial, Answer | None]:
    """执行一个位置。

    Args:
        plan: 冻结的计划。
        slot: 位置。
        target: 被测系统。
        case: 用例。
        timeout_s: 时限，单位秒。

    Returns:
        执行记录与回答。
    """
    started_at, started = datetime.now(UTC), time.perf_counter()
    key = f"{plan.digest[7:23]}-{slot.slot}"
    try:
        async with asyncio.timeout(timeout_s):
            response = await target.ask(case, key)
    except TimeoutError:
        response = Response("timeout", Answer(error={"code": "timeout"}))
    except Unreachable:
        response = Response("infra_error", Answer())
    elapsed_ms = (time.perf_counter() - started) * 1000
    trial = Trial(
        plan_digest=plan.digest,
        slot=slot,
        status=response.status,
        started_at=started_at,
        duration_ms=elapsed_ms,
        usage=response.usage,
        trace_id=response.trace_id,
    )
    return trial, None if response.status == "infra_error" else response.answer
