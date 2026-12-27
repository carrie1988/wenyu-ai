"""任务受理、领取、围栏、等待与取消的并发测试，全部使用真实 PostgreSQL。"""

import functools
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest

from tests.kernel import Kernel, sqlstate, together

# 并发竞争测试的重复轮数。默认值足以在数秒内覆盖两种先后顺序，发布前验收使用 1000。
RACE_ROUNDS = int(os.environ.get("RACE_ROUNDS", "150"))


def test_same_request_key_creates_one_run(kernel: Kernel) -> None:
    """相同请求键并发受理只产生一个任务，内容不同则拒绝。"""
    outcomes = together([lambda: kernel.accept("same")] * 40)
    results = [item for item in outcomes if isinstance(item, tuple)]
    assert len(results) == 40
    assert len({run_id for run_id, _ in results}) == 1
    assert sum(created for _, created in results) == 1
    with pytest.raises(psycopg.Error) as error:
        kernel.accept("same", digest="other")
    assert sqlstate(error.value) == "AW002"


def test_queue_limit_is_explicit(kernel: Kernel) -> None:
    """排队达到上限时明确拒绝，已受理的请求仍可查询。"""
    kernel.add_instance("small", max_queued=2)
    first, _ = kernel.accept("a", "small")
    kernel.accept("b", "small")
    with pytest.raises(psycopg.Error) as error:
        kernel.accept("c", "small")
    assert sqlstate(error.value) == "AW004"
    assert kernel.accept("a", "small") == (first, False)


def test_claims_respect_limit_and_never_overlap(kernel: Kernel) -> None:
    """多个 Worker 同时领取时，不重复领取，也不超过实例并发上限。"""
    kernel.add_instance("limited", max_running=3)
    for index in range(30):
        kernel.accept(f"k{index}", "limited")
    outcomes = together([lambda: [kernel.claim() for _ in range(10)]] * 8)
    claimed = [run for batch in outcomes if isinstance(batch, list) for run in batch if run]
    assert len(claimed) == len(set(claimed)) == 3


def test_run_is_only_claimed_by_workers_of_its_release(kernel: Kernel) -> None:
    """任务由受理时的版本执行：实例改指新版本后，新版本的 Worker 领不到旧任务，旧版本仍然可以。"""
    old, _ = kernel.accept("before")
    newer = f"{kernel.release}-new"
    kernel.owner(
        "INSERT INTO agentweft.releases (release_id, app_id, manifest, manifest_digest) "
        "VALUES (%s, 'demo', '{}', 'd') RETURNING 1",
        newer,
    )
    kernel.owner(
        "UPDATE agentweft.app_instances SET release_id = %s WHERE tenant_id = %s RETURNING 1",
        *(newer, kernel.tenant),
    )
    new, _ = kernel.accept("after")
    for releases, expected in ((newer, new), (kernel.release, old)):
        rows = kernel.query(
            "dev_worker",
            "SELECT run_id FROM agentweft.claim_run('w', %s, '30 s'), generate_series(1, 2)",
            [releases],
        )
        assert {row[0] for row in rows} == {expected}


def test_busy_instance_does_not_starve_others(kernel: Kernel) -> None:
    """一个实例积压大量任务时，其他实例仍能及时得到执行。"""
    kernel.add_instance("busy", max_running=50)
    kernel.add_instance("quiet", max_running=50)
    for index in range(100):
        kernel.accept(f"b{index}", "busy")
    quiet, _ = kernel.accept("q", "quiet")
    first_four = [kernel.claim() for _ in range(4)]
    assert quiet in {run[0] for run in first_four if run}


def test_stale_worker_cannot_write_anything(kernel: Kernel) -> None:
    """失租的旧执行者对任务的每一种写入都被拒绝，新执行者的结果不变。"""
    kernel.accept("k")
    stale = kernel.claim("old", lease="0 s")
    current = kernel.claim("new")
    assert stale and current and stale[0] == current[0] and current[1] == stale[1] + 1
    key = (kernel.tenant, stale[0], stale[1])
    writes = [
        ("SELECT agentweft.hold_lease(%s, %s, %s)", key),
        ("SELECT agentweft.renew_run(%s, %s, %s, '30 s')", key),
        ('SELECT agentweft.append_events(%s, %s, %s, \'[{"kind":"progress"}]\')', key),
        (
            'SELECT agentweft.park_run(%s, %s, %s, \'[{"wait_id":"w","kind":"input"}]\')',
            key,
        ),
        ("SELECT agentweft.finish_run(%s, %s, %s, 'succeeded', '{}', NULL)", key),
    ]
    outcomes = together(
        [functools.partial(kernel.query, "dev_worker", text, *args) for text, args in writes]
        + [lambda: kernel.propose(stale, "b")]
    )
    assert [sqlstate(item) for item in outcomes] == ["AW001"] * 6
    kernel.finish(current)
    assert kernel.run_state(current[0]) == "succeeded"


def test_crashing_run_stops_after_limit(kernel: Kernel) -> None:
    """反复使进程崩溃的任务最终失败，不会无限占用 Worker。"""
    run_id, _ = kernel.accept("poison")
    epochs = [kernel.claim(lease="0 s") for _ in range(8)]
    assert [bool(item) for item in epochs] == [True] * 6 + [False] * 2
    assert kernel.run_state(run_id) == "failed"


def test_completion_racing_with_park_never_loses_wakeup(kernel: Kernel) -> None:
    """动作完成与任务进入等待同时发生时，任务必定重新排队。"""
    for index in range(RACE_ROUNDS):
        run = kernel.running(f"k{index}")
        action_id, _, _ = kernel.propose(run, f"b{index}")
        action = kernel.claim_action()
        assert action[0] == action_id
        wait: dict[str, object] = {"wait_id": "w", "kind": "action", "action_id": action_id}
        outcomes = together(
            [
                functools.partial(kernel.park, run, [wait]),
                functools.partial(kernel.settle, action, "succeeded"),
            ]
        )
        assert not [item for item in outcomes if isinstance(item, Exception)]
        assert kernel.run_state(run[0]) == "queued", f"第 {index} 轮丢失唤醒"
        resumed = kernel.claim()
        assert resumed and resumed[0] == run[0]
        kernel.finish(resumed)


def test_action_finished_before_park_does_not_block_run(kernel: Kernel) -> None:
    """动作在任务进入等待之前就已完成时，任务直接重新排队。

    并发竞争测试很少出现这种先后顺序，因此单独固定。
    """
    run = kernel.running()
    action_id, _, _ = kernel.propose(run, "b")
    kernel.settle(kernel.claim_action(), "succeeded")
    assert (
        kernel.park(run, [{"wait_id": "w", "kind": "action", "action_id": action_id}]) == "queued"
    )


def wait_until_blocked(kernel: Kernel) -> None:
    """等到有一条连接正在等待行锁，用来固定并发顺序。

    Args:
        kernel: 内核访问对象。
    """
    deadline = time.monotonic() + 5
    statement = "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock'"
    while kernel.owner(statement) == [(0,)]:
        assert time.monotonic() < deadline, "没有出现预期的锁等待"
        time.sleep(0.01)


def test_terminal_event_stays_last_when_action_changes(kernel: Kernel) -> None:
    """任务正在结束时动作发生变化，终态事件仍是最后一条。"""
    run = kernel.running()
    kernel.propose(run, "b")
    action = kernel.claim_action()
    with ThreadPoolExecutor(1) as pool:
        with kernel.connection("dev_worker") as connection, connection.transaction():
            connection.execute(
                "SELECT agentweft.finish_run(%s, %s, %s, 'succeeded', '{}', NULL)",
                (kernel.tenant, *run),
            )
            settled = pool.submit(kernel.settle, action, "unknown")
            wait_until_blocked(kernel)
        assert settled.result()
    kinds = kernel.owner(
        "SELECT kind FROM agentweft.run_events WHERE run_id = %s ORDER BY seq", run[0]
    )
    assert kinds == [("run.accepted",), ("run.started",), ("run.succeeded",)]


def test_only_due_timers_wake_runs(kernel: Kernel) -> None:
    """到期的定时器唤醒任务，未到期的不受影响。"""
    due, later = kernel.running("due"), kernel.running("later")
    kernel.park(due, [{"wait_id": "t", "kind": "timer", "due_at": "2020-01-01T00:00:00Z"}])
    kernel.park(later, [{"wait_id": "t", "kind": "timer", "due_at": "2999-01-01T00:00:00Z"}])
    kernel.query("dev_worker", "SELECT agentweft.wake_due_timers(100)")
    assert (kernel.run_state(due[0]), kernel.run_state(later[0])) == ("queued", "waiting")


def test_cancel_racing_with_finish_has_one_terminal_state(kernel: Kernel) -> None:
    """取消与完成同时发生时，只产生一个终态事件。"""
    for index in range(RACE_ROUNDS):
        run = kernel.running(f"k{index}")
        finish = functools.partial(kernel.finish, run)
        cancel = functools.partial(
            kernel.query,
            "dev_api",
            "SELECT agentweft.cancel_run(%s, %s, 'user')",
            *(kernel.tenant, run[0]),
        )
        outcomes = together([finish, cancel])
        assert not [item for item in outcomes if isinstance(item, Exception)]
    terminal = kernel.owner(
        "SELECT run_id, count(*) FROM agentweft.run_events WHERE tenant_id = %s "
        "AND kind IN ('run.succeeded', 'run.cancelled', 'run.failed') GROUP BY run_id",
        kernel.tenant,
    )
    assert len(terminal) == RACE_ROUNDS
    assert {count for _, count in terminal} == {1}


def test_event_sequence_is_contiguous(kernel: Kernel) -> None:
    """并行分支同时写事件时，序号仍连续且不重复。"""
    run = kernel.running()
    batch = '[{"kind":"progress","payload":{}},{"kind":"progress","payload":{}}]'
    append = functools.partial(
        kernel.query,
        "dev_worker",
        "SELECT agentweft.append_events(%s, %s, %s, %s)",
        *(kernel.tenant, *run, batch),
    )
    together([append] * 20)
    rows = kernel.owner(
        "SELECT seq FROM agentweft.run_events WHERE run_id = %s ORDER BY seq", run[0]
    )
    assert [seq for (seq,) in rows] == list(range(1, 43))


def test_session_update_has_one_winner(kernel: Kernel) -> None:
    """并发更新同一会话版本时只有一个成功。"""
    session = uuid.uuid4()
    statement = "SELECT agentweft.save_session(%s, 'main', %s, 'user', %s, '{}')"
    kernel.query("dev_api", statement, kernel.tenant, session, 0)
    for version in range(1, RACE_ROUNDS + 1):
        update = functools.partial(
            kernel.query, "dev_api", statement, kernel.tenant, session, version
        )
        outcomes = together([update] * 4)
        assert sorted(sqlstate(item) or "ok" for item in outcomes) == ["AW003"] * 3 + ["ok"]
