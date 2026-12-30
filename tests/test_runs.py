"""任务受理、领取、围栏、等待与取消的并发测试，全部使用真实 PostgreSQL。"""

import functools
import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest

from tests.kernel import Kernel, sqlstate, together, wait_until_blocked

# 并发竞争测试的重复轮数。默认值足以在数秒内覆盖两种先后顺序，发布前验收使用 1000。
RACE_ROUNDS = int(os.environ.get("RACE_ROUNDS", "150"))


def cancel(kernel: Kernel, run_id: uuid.UUID) -> str:
    """以发起人身份请求取消任务。

    Args:
        kernel: 内核访问对象。
        run_id: 任务编号。

    Returns:
        请求之后的任务状态。
    """
    statement = "SELECT agentweft.cancel_run(%s, %s, 'user')"
    return str(kernel.query("dev_api", statement, kernel.tenant, run_id)[0][0])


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


def test_limit_counts_a_claim_that_is_not_committed_yet(kernel: Kernel) -> None:
    """另一个 Worker 的领取还没有提交时，同样不能超过实例并发上限。

    同时领取的测试在核数少的机器上很少出现这种重叠，因此单独固定。
    """
    kernel.add_instance("single", max_running=1)
    for key in ("first", "second"):
        kernel.accept(key, "single")
    with kernel.connection("dev_worker") as connection, connection.transaction():
        claimed = connection.execute(
            "SELECT run_id FROM agentweft.claim_run('other', %s, '30 s')", ([kernel.release],)
        ).fetchone()
        assert claimed
        assert kernel.claim() is None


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
        ("SELECT agentweft.append_events(%s, %s, %s, gen_random_uuid(), '[]')", key),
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


def test_repeated_claim_returns_the_same_run(kernel: Kernel) -> None:
    """没有收到领取应答时，沿用编号取回同一个任务并续租，不计为崩溃，也不影响其他任务。"""
    kernel.accept("k")
    kernel.accept("other")
    first = kernel.claim("w#1", lease="0 s")
    assert kernel.claim("w#1", repeated=True) == first
    second = kernel.claim("w#2")
    assert first and second and second[0] != first[0]
    assert kernel.claim("w#3") is None
    kernel.finish(first)


def test_repeated_claim_does_not_return_a_run_taken_over(kernel: Kernel) -> None:
    """任务已被其他执行者接管时，沿用编号只会领取新的任务。"""
    kernel.accept("k")
    lost = kernel.claim("w#1", lease="0 s")
    current = kernel.claim("w#2")
    assert lost and current and current[0] == lost[0]
    assert kernel.claim("w#1", repeated=True) is None
    kernel.accept("next")
    fresh = kernel.claim("w#1", repeated=True)
    assert fresh and fresh[0] != lost[0]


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


def test_runs_that_moved_on_do_not_use_up_the_timer_batch(kernel: Kernel) -> None:
    """已被输入唤醒的任务仍留有到期的定时器，不能占满每批名额而让其他任务一直不被唤醒。"""
    past = "2020-01-01T00:00:00Z"
    answered = kernel.running("answered")
    waits: list[dict[str, object]] = [
        {"wait_id": "i", "kind": "input"},
        {"wait_id": "t", "kind": "timer", "due_at": past},
    ]
    kernel.park(answered, waits)
    kernel.query(
        "dev_api",
        "SELECT agentweft.submit_input(%s, %s, 'i', '1')",
        *(kernel.tenant, answered[0]),
    )
    kernel.owner(
        "UPDATE agentweft.runs SET available_at = 'infinity' WHERE run_id = %s", answered[0]
    )
    sleeping = kernel.running("sleeping")
    kernel.park(sleeping, [{"wait_id": "t", "kind": "timer", "due_at": past}])
    kernel.query("dev_worker", "SELECT agentweft.wake_due_timers(1)")
    assert kernel.run_state(sleeping[0]) == "queued"


@pytest.mark.parametrize(
    "leave",
    [
        """SELECT agentweft.park_run(%s, %s, %s, '[{"wait_id":"w","kind":"input"}]')""",
        "SELECT agentweft.requeue_run(%s, %s, %s, '1 s')",
        "SELECT agentweft.finish_run(%s, %s, %s, 'failed', NULL, '{}')",
    ],
)
def test_cancel_wins_over_everything_but_success(kernel: Kernel, leave: str) -> None:
    """执行中的任务请求取消后，无论它随后等待、重试还是失败，都以取消结束。"""
    run = kernel.running()
    assert cancel(kernel, run[0]) == "running"
    kernel.query("dev_worker", leave, kernel.tenant, *run)
    assert kernel.run_state(run[0]) == "cancelled"
    waits = "SELECT count(*) FROM agentweft.run_waits WHERE run_id = %s"
    assert kernel.owner(waits, run[0]) == [(0,)]


def test_cancelled_run_is_not_handed_to_another_worker(kernel: Kernel) -> None:
    """请求取消后执行者崩溃，任务直接结束，不再重新执行。"""
    kernel.accept("k")
    run = kernel.claim(lease="0 s")
    assert run and cancel(kernel, run[0]) == "running"
    assert kernel.claim() is None
    assert kernel.run_state(run[0]) == "cancelled"


def test_cancelled_run_cannot_register_new_actions(kernel: Kernel) -> None:
    """请求取消后，重放只能取回已有的动作，不能产生新的写入。"""
    run = kernel.running()
    known, _, _ = kernel.propose(run, "known")
    cancel(kernel, run[0])
    assert kernel.propose(run, "known") == (known, "cancelled", False)
    with pytest.raises(psycopg.Error) as error:
        kernel.propose(run, "new")
    assert sqlstate(error.value) == "AW007"


def test_action_registered_while_cancelling_is_cancelled_too(kernel: Kernel) -> None:
    """取消开始之后、锁定任务之前登记的动作同样被取消，不会留下来被执行。"""
    run = kernel.running()
    with ThreadPoolExecutor(1) as pool:
        with kernel.connection("dev_worker") as connection, connection.transaction():
            row = connection.execute(
                "SELECT action_id FROM agentweft.propose_action(%s, %s, %s, 'main', 'user', "
                "'auth', %s, 'simulator', 'b', '{}', 'd', NULL, NULL)",
                (kernel.tenant, *run, kernel.operation),
            ).fetchone()
            cancelling = pool.submit(cancel, kernel, run[0])
            wait_until_blocked(kernel)
        assert cancelling.result() == "running"
    assert row and kernel.action_state(row[0]) == "cancelled"


def test_progress_clears_the_crash_count(kernel: Kernel) -> None:
    """任务有了新进展后重新计算接管次数；失租的执行者不能清零。"""
    kernel.accept("k")
    crashed = [kernel.claim(lease="0 s") for _ in range(4)]
    current = kernel.claim()
    assert crashed[-1] and current
    takeovers = "SELECT takeovers FROM agentweft.runs WHERE run_id = %s"
    progress = "SELECT agentweft.mark_progress(%s, %s, %s)"
    with pytest.raises(psycopg.Error) as error:
        kernel.query("dev_worker", progress, kernel.tenant, *crashed[-1])
    assert sqlstate(error.value) == "AW001"
    assert kernel.owner(takeovers, current[0]) == [(4,)]
    kernel.query("dev_worker", progress, kernel.tenant, *current)
    assert kernel.owner(takeovers, current[0]) == [(0,)]


def test_cancel_racing_with_finish_has_one_terminal_state(kernel: Kernel) -> None:
    """取消与完成同时发生时，只产生一个终态事件。"""
    for index in range(RACE_ROUNDS):
        run = kernel.running(f"k{index}")
        finish = functools.partial(kernel.finish, run)
        outcomes = together([finish, functools.partial(cancel, kernel, run[0])])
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
        "SELECT agentweft.append_events(%s, %s, %s, gen_random_uuid(), %s)",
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
