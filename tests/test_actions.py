"""受控写入的去重、审批、执行与对账测试，全部使用真实 PostgreSQL。"""

import asyncio
import functools
import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest

from agentweft.storage.actions import ActionStore
from agentweft.storage.database import Database
from tests.kernel import Kernel, sqlstate, together, wait_until_blocked

# 需要审批的提案参数。
APPROVAL: dict[str, object] = {"role": "dispatcher", "ttl_s": 3600}


def decide(kernel: Kernel, action_id: uuid.UUID, subject: str, digest: str = "d") -> None:
    """批准一个动作。

    Args:
        kernel: 内核访问对象。
        action_id: 动作编号。
        subject: 审批人。
        digest: 审批人看到的参数摘要。
    """
    approval = kernel.owner(
        "SELECT approval_id FROM agentweft.approvals WHERE action_id = %s", action_id
    )[0][0]
    kernel.query(
        "dev_api",
        "SELECT agentweft.decide_approval(%s, %s, %s, true, %s)",
        *(kernel.tenant, approval, subject, digest),
    )


def test_one_action_per_business_intent(kernel: Kernel) -> None:
    """任务与工具网关并发提交同一业务键，只登记一个动作；参数不同则拒绝。"""
    run = kernel.running()
    jobs = [lambda: kernel.propose(run, "alarm-1")] * 50
    jobs += [lambda: kernel.propose(None, "alarm-1")] * 50
    outcomes = together(jobs)
    results = [item for item in outcomes if isinstance(item, tuple)]
    assert len(results) == 100
    assert len({item[0] for item in results}) == 1
    assert sum(item[2] for item in results) == 1
    with pytest.raises(psycopg.Error) as error:
        kernel.propose(run, "alarm-1", digest="changed")
    assert sqlstate(error.value) == "AW010"


def test_same_intent_waits_for_a_proposal_that_is_not_committed_yet(kernel: Kernel) -> None:
    """同一业务键的提案还没有提交时，后来的提案等它结束，并得到同一个动作。

    同时提交的测试在核数少的机器上很少出现这种重叠，因此单独固定。
    """
    first, second = kernel.running("first"), kernel.running("second")
    with ThreadPoolExecutor(1) as pool:
        with kernel.connection("dev_worker") as connection, connection.transaction():
            row = connection.execute(
                "SELECT action_id FROM agentweft.propose_action(%s, %s, %s, 'main', 'user', "
                "'auth', %s, 'simulator', 'alarm-1', '{}', 'd', NULL, NULL)",
                (kernel.tenant, *first, kernel.operation),
            ).fetchone()
            later = pool.submit(kernel.propose, second, "alarm-1", approval=None)
            wait_until_blocked(kernel)
        action_id, _, created = later.result()
    assert row and (action_id, created) == (row[0], False)


def test_replay_returns_rejected_action_but_new_run_can_retry(kernel: Kernel) -> None:
    """同一任务重放得到原来被拒的动作；新任务可以重新申请。"""
    first = kernel.running("first")
    action_id, _, _ = kernel.propose(first, "alarm-2", approval=APPROVAL)
    kernel.query("dev_api", "SELECT agentweft.cancel_run(%s, %s, 'user')", kernel.tenant, first[0])
    assert kernel.action_state(action_id) == "cancelled"
    assert kernel.propose(first, "alarm-2", approval=APPROVAL) == (action_id, "cancelled", False)
    second = kernel.running("second")
    retried, state, created = kernel.propose(second, "alarm-2", approval=APPROVAL)
    assert (retried != action_id, state, created) == (True, "pending_approval", True)


def test_invalid_approvals_never_execute(kernel: Kernel) -> None:
    """发起人自批、参数摘要不符、过期和重复决定都被拒绝，动作不会执行。"""
    run = kernel.running()
    action_id, _, _ = kernel.propose(run, "alarm-3", approval=APPROVAL)
    for subject, digest, code in (("user", "d", "AW009"), ("boss", "changed", "AW008")):
        with pytest.raises(psycopg.Error) as error:
            decide(kernel, action_id, subject, digest)
        assert sqlstate(error.value) == code
    decide(kernel, action_id, "boss")
    with pytest.raises(psycopg.Error) as error:
        decide(kernel, action_id, "boss")
    assert sqlstate(error.value) == "AW006"
    assert kernel.action_state(action_id) == "approved"

    expired, _, _ = kernel.propose(run, "alarm-4", approval={**APPROVAL, "ttl_s": 0})
    with pytest.raises(psycopg.Error):
        decide(kernel, expired, "boss")
    kernel.query("dev_executor", "SELECT agentweft.sweep_actions(1000)")
    assert kernel.action_state(expired) == "expired"


def test_lost_executor_leads_to_reconciliation_not_resubmission(kernel: Kernel) -> None:
    """执行器失联后动作转为结果不明，只能对账，不能直接再次提交。"""
    run = kernel.running()
    action_id, _, _ = kernel.propose(run, "alarm-5")
    lost = kernel.claim_action(lease="0 s")
    kernel.query("dev_executor", "SELECT agentweft.sweep_actions(1000)")
    assert kernel.action_state(action_id) == "unknown"
    with pytest.raises(AssertionError):
        kernel.claim_action("dispatch")
    current = kernel.claim_action("reconcile")
    assert current == (action_id, lost[1] + 1)

    # 旧执行器迟到的回执不改变状态，但保留为证据。
    assert kernel.settle(lost, "succeeded") is False
    assert kernel.action_state(action_id) == "unknown"
    late = kernel.owner(
        "SELECT detail -> 'receipt' ->> 'order_no' FROM agentweft.action_events "
        "WHERE action_id = %s AND kind = 'late_result'",
        action_id,
    )
    assert late == [("A1",)]
    assert kernel.settle(current, "succeeded") is True
    assert kernel.action_state(action_id) == "succeeded"


def test_repeated_claim_returns_the_same_action(kernel: Kernel) -> None:
    """没有收到领取应答时，沿用编号取回同一个动作并续租，不转为结果不明。"""
    action_id, _, _ = kernel.propose(kernel.running(), "alarm-7")
    first = kernel.claim_action(lease="0 s")
    assert kernel.claim_action(repeated=True) == first
    kernel.query("dev_executor", "SELECT agentweft.sweep_actions(1000)")
    assert kernel.action_state(action_id) == "dispatching"
    assert kernel.settle(first, "succeeded")


def test_repeated_claim_never_dispatches_an_unknown_action(kernel: Kernel) -> None:
    """动作已转为结果不明时，沿用提交的编号也不能再次提交。"""
    kernel.propose(kernel.running(), "alarm-8")
    kernel.claim_action(lease="0 s")
    kernel.query("dev_executor", "SELECT agentweft.sweep_actions(1000)")
    with pytest.raises(AssertionError):
        kernel.claim_action(repeated=True)
    kernel.claim_action("reconcile")
    with pytest.raises(AssertionError):
        kernel.claim_action(repeated=True)


def test_settling_time_starts_after_the_request_was_sent(kernel: Kernel) -> None:
    """生效期限从结果不明算起：领取与发出之间可能隔了很久，从领取算起会过早重发。"""
    action_id, _, _ = kernel.propose(kernel.running(), "alarm-9")
    action = kernel.claim_action()
    kernel.owner(
        "UPDATE agentweft.action_events SET created_at = created_at - interval '1 hour' "
        "WHERE action_id = %s",
        action_id,
    )
    kernel.settle(action, "unknown")

    async def scenario() -> float:
        """查询已持续多久。"""
        database = Database(kernel.database.dsn("dev_executor"))
        await database.open()
        try:
            return await ActionStore(database).unknown_for_s(kernel.tenant, action_id)
        finally:
            await database.close()

    assert 0 <= asyncio.run(scenario()) < 60


def test_resubmission_requires_confirmed_absence(kernel: Kernel) -> None:
    """只有对账确认未生效后才能重新提交。"""
    run = kernel.running()
    action_id, _, _ = kernel.propose(run, "alarm-6")
    first = kernel.claim_action()
    with pytest.raises(psycopg.Error):
        kernel.settle(first, "resubmit")
    assert kernel.settle(first, "unknown")
    assert kernel.settle(kernel.claim_action("reconcile"), "resubmit")
    assert kernel.claim_action()[0] == action_id


def test_waiting_run_reports_action_changes_until_it_ends(kernel: Kernel) -> None:
    """任务等待期间，动作的每次变化都写入任务事件；任务结束后不再追加。"""
    run = kernel.running()
    action_id, _, _ = kernel.propose(run, "alarm-11", approval=APPROVAL)
    kernel.park(run, [{"wait_id": "w", "kind": "action", "action_id": action_id}])
    decide(kernel, action_id, "boss")
    assert kernel.settle(kernel.claim_action(), "unknown")
    kernel.query("dev_api", "SELECT agentweft.cancel_run(%s, %s, 'user')", kernel.tenant, run[0])
    assert kernel.settle(kernel.claim_action("reconcile"), "succeeded")
    events = kernel.owner(
        "SELECT kind, payload ->> 'state', payload -> 'waits' FROM agentweft.run_events "
        "WHERE run_id = %s ORDER BY seq OFFSET 2",
        run[0],
    )
    assert events == [
        ("run.waiting", None, [{"wait_id": "w", "kind": "action"}]),
        ("action.updated", "approved", None),
        ("action.updated", "unknown", None),
        ("run.cancelled", None, None),
    ]
    assert kernel.action_state(action_id) == "succeeded"


def test_success_is_written_with_audit_or_not_at_all(kernel: Kernel) -> None:
    """审计写入失败时，动作状态一并回滚。"""
    run = kernel.running()
    action_id, _, _ = kernel.propose(run, "alarm-7")
    kernel.owner(
        "ALTER TABLE agentweft.action_events ADD CONSTRAINT blocked CHECK (false) NOT VALID"
    )
    try:
        with pytest.raises(psycopg.errors.CheckViolation):
            kernel.claim_action()
        assert kernel.action_state(action_id) == "approved"
    finally:
        kernel.owner("ALTER TABLE agentweft.action_events DROP CONSTRAINT blocked")


def test_kill_switch_blocks_new_submissions_only(kernel: Kernel) -> None:
    """停用写动作后不能再提交，但已发出的动作仍可对账。"""
    run = kernel.running()
    kernel.propose(run, "alarm-8")
    assert kernel.settle(kernel.claim_action(), "unknown")
    kernel.propose(run, "alarm-9")
    kernel.admin(
        "INSERT INTO agentweft.switches (tenant_id, kind, name, disabled_by, reason) "
        "VALUES (%s, 'operation', %s, 'ops', '演练')",
        *(kernel.tenant, kernel.operation),
    )
    with pytest.raises(AssertionError):
        kernel.claim_action("dispatch")
    with pytest.raises(psycopg.Error) as error:
        kernel.propose(run, "alarm-10")
    assert sqlstate(error.value) == "AW005"
    assert kernel.claim_action("reconcile")


def test_production_connector_requires_evidence(kernel: Kernel) -> None:
    """没有真实联调证据的连接器不能登记为生产环境。"""
    statement = (
        "INSERT INTO agentweft.connectors (operation, environment, recovery, settle, evidence_ref) "
        "VALUES (%s, 'production', 'lookup', '30 s', %s)"
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        kernel.admin(statement, f"sms.{kernel.tenant}", None)
    kernel.admin(statement, f"sms.{kernel.tenant}", "report-1")


def test_roles_cannot_bypass_functions_or_tenants(kernel: Kernel) -> None:
    """运行角色不能直接改表，接口角色读不到其他租户的数据。"""
    kernel.accept("mine")
    for login in ("dev_api", "dev_worker", "dev_executor"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            kernel.query(login, "UPDATE agentweft.runs SET state = 'queued'")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        kernel.query("dev_worker", "SELECT agentweft.claim_action('x','dispatch','{}','s','1 s')")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        kernel.admin("SELECT * FROM agentweft.actions")
    count = functools.partial(kernel.query, "dev_api", "SELECT count(*) FROM agentweft.runs")
    assert count() == [(1,)]
    kernel.query("dev_api", "SELECT set_config('agentweft.tenant_id', 'other', false)")
    assert count() == [(0,)]
