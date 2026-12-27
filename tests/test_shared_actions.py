"""多个任务提出同一写入时共用一个动作：都能被唤醒，重放得到同一个动作，取消互不影响。"""

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.kernel import Kernel, wait_until_blocked


def _pair(kernel: Kernel) -> tuple[tuple[uuid.UUID, int], tuple[uuid.UUID, int], uuid.UUID]:
    """让两个任务提出同一写入。

    Args:
        kernel: 内核访问对象。

    Returns:
        首先提出的任务、随后加入的任务与动作编号。
    """
    first, second = kernel.running("first"), kernel.running("second")
    action_id, _, _ = kernel.propose(first, "shared")
    assert kernel.propose(second, "shared")[0] == action_id
    return first, second, action_id


def _cancel(kernel: Kernel, run: tuple[uuid.UUID, int]) -> None:
    """由发起人取消任务。

    Args:
        kernel: 内核访问对象。
        run: 任务编号与代次。
    """
    kernel.query("dev_api", "SELECT agentweft.cancel_run(%s, %s, 'user')", kernel.tenant, run[0])


def test_joined_run_wakes_up_when_the_action_finishes_while_it_parks(kernel: Kernel) -> None:
    """动作正在写回结果时，加入者进入等待：它要么看到结果，要么被唤醒，不会永远等待。"""
    _, joined, action_id = _pair(kernel)
    action = kernel.claim_action()
    waits: list[dict[str, object]] = [{"wait_id": "w", "kind": "action", "action_id": action_id}]
    with ThreadPoolExecutor(1) as pool:
        with kernel.connection("dev_executor") as connection, connection.transaction():
            connection.execute(
                "SELECT agentweft.settle_action(%s, %s, %s, 'x', 'succeeded', '{}', NULL)",
                (kernel.tenant, *action),
            )
            parked = pool.submit(kernel.park, joined, waits)
            wait_until_blocked(kernel)
        assert parked.result() == "queued"


def test_parking_run_does_not_hide_the_action_from_executors(kernel: Kernel) -> None:
    """任务正在进入等待时，执行器仍能领取它等待的动作，不必再等一个查询间隔。"""
    run = kernel.running()
    action_id, _, _ = kernel.propose(run, "k")
    waits = f'[{{"wait_id": "w", "kind": "action", "action_id": "{action_id}"}}]'
    with kernel.connection("dev_worker") as connection, connection.transaction():
        connection.execute(
            "SELECT agentweft.park_run(%s, %s, %s, %s)", (kernel.tenant, *run, waits)
        )
        assert kernel.claim_action()[0] == action_id


def test_replay_returns_the_joined_action_even_after_it_failed(kernel: Kernel) -> None:
    """加入者重放时得到同一个已失败的动作，不会再登记并执行一次；新任务可以重新申请。"""
    _, joined, action_id = _pair(kernel)
    kernel.settle(kernel.claim_action(), "failed")
    assert kernel.propose(joined, "shared") == (action_id, "failed", False)
    retried, _, created = kernel.propose(kernel.running("third"), "shared")
    assert (retried != action_id, created) == (True, True)


@pytest.mark.parametrize("finished", [False, True])
def test_cancelling_keeps_the_action_others_still_need(kernel: Kernel, finished: bool) -> None:
    """取消首先提出的任务时，其他任务共用的动作继续执行，即使那个任务还没等待或已经成功。"""
    first, joined, action_id = _pair(kernel)
    if finished:
        kernel.finish(joined)
    _cancel(kernel, first)
    assert kernel.action_state(action_id) == "approved"


def test_action_is_cancelled_once_nobody_needs_it(kernel: Kernel) -> None:
    """共用动作的任务先后都取消时，动作随最后一个任务取消，不会在无人需要时执行。"""
    first, joined, action_id = _pair(kernel)
    kernel.park(joined, [{"wait_id": "w", "kind": "action", "action_id": action_id}])
    _cancel(kernel, first)
    assert kernel.action_state(action_id) == "approved"
    _cancel(kernel, joined)
    assert kernel.action_state(action_id) == "cancelled"
