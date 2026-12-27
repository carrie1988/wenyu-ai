"""变异检查：逐个改坏数据库函数中的关键逻辑，确认测试会失败。

在临时副本中进行，不改动仓库；副本通过 PYTHONPATH 优先于已安装的包。
新增关键逻辑时，应同时在这里增加一个改坏的版本。
"""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

# 仓库根目录。
ROOT = Path(__file__).resolve().parents[1]
# 框架源码目录，相对仓库根。
SOURCE = Path("packages/agentweft/src")
# 参与检查的测试，全部只依赖数据库。
TARGETS = (
    "tests/test_runs.py",
    "tests/test_actions.py",
    "tests/test_shared_actions.py",
    "tests/test_publishing.py",
)
# 同时运行的副本数，每个副本启动一个临时数据库。
PARALLEL = 4


@dataclass(frozen=True)
class Mutant:
    """一处故意改坏的逻辑。

    Attributes:
        name: 改坏的内容。
        before: 原文，必须在迁移脚本中只出现一次。
        after: 改坏后的内容。
    """

    name: str
    before: str
    after: str


# 每个版本对应一条不能失守的约束。
MUTANTS = (
    Mutant("通知前不锁定任务", "ORDER BY run_id FOR UPDATE\n    LOOP", "ORDER BY run_id\n    LOOP"),
    Mutant(
        "只通知已进入等待的任务",
        "FROM runs WHERE tenant_id = p_tenant AND run_id IN (",
        "FROM runs WHERE tenant_id = p_tenant AND state = 'waiting' AND run_id IN (",
    ),
    Mutant(
        "进入等待时不补查动作",
        "'expired', 'cancelled');\n    v_state",
        "'expired', 'cancelled') AND false;\n    v_state",
    ),
    Mutant(
        "领取其他版本的任务",
        "AND r.release_id = ANY (p_releases)\n             ORDER BY r.available_at",
        "ORDER BY r.available_at",
    ),
    Mutant("领取后不重新计数", ">= v_group.max_running;", ">= 1000000;"),
    Mutant(
        "领取不串行化", "NOT pg_try_advisory_xact_lock(", "false AND NOT pg_try_advisory_xact_lock("
    ),
    Mutant("不按占用比例排序", "/ i.max_running, random()", "* 0, i.instance_id"),
    Mutant(
        "围栏不核对代次",
        "AND lease_epoch = p_epoch AND lease_until > clock_timestamp()\n       FOR SHARE",
        "FOR SHARE",
    ),
    Mutant(
        "业务键不唯一",
        "CREATE UNIQUE INDEX actions_one_live_intent",
        "CREATE INDEX actions_one_live_intent",
    ),
    Mutant("失联动作直接重发", "'unknown', 'system',\n", "'approved', 'system',\n"),
    Mutant("采用迟到的结果", "IF v_action.lease_epoch <> p_epoch OR ", "IF "),
    Mutant("允许自批", "AND NOT v_approval.allow_self THEN", "AND false THEN"),
    Mutant("审批不核对摘要", "IF v_approval.params_digest <> p_digest THEN", "IF false THEN"),
    Mutant("停用开关不生效", "p_mode = 'reconcile' OR NOT EXISTS", "true OR NOT EXISTS"),
    Mutant(
        "接口角色可读全部租户",
        "USING (tenant_id = current_setting(''agentweft.tenant_id'', true))",
        "USING (true)",
    ),
    Mutant(
        "取消覆盖已完成任务",
        "IF v_state IN ('queued', 'waiting') THEN",
        "IF v_state IN ('queued', 'waiting', 'succeeded') THEN",
    ),
    Mutant("任务结束后仍追加事件", "CONTINUE WHEN v_run.finished;", "CONTINUE WHEN false;"),
    Mutant(
        "等待期间不通知动作变化",
        "CONTINUE WHEN v_run.finished;",
        "CONTINUE WHEN v_run.finished OR NOT v_final;",
    ),
    Mutant("进入等待前不锁定动作", "ORDER BY action_id FOR KEY SHARE;", "ORDER BY action_id;"),
    Mutant(
        "领取跳过正要被等待的动作",
        "LIMIT 1 FOR NO KEY UPDATE SKIP LOCKED",
        "LIMIT 1 FOR UPDATE SKIP LOCKED",
    ),
    Mutant("重放不认加入过的动作", "AND (p.own OR a.state NOT IN", "AND (a.state NOT IN"),
    Mutant(
        "取消他人仍需要的动作",
        "AND e.detail ->> 'run_id' IS DISTINCT FROM p_run::text\n",
        "AND false\n",
    ),
    Mutant("无人需要的动作继续执行", "AND r.cancel_requested_at IS NULL)", ")"),
    Mutant("重发的事件写入两次", "AND last_batch IS DISTINCT FROM p_batch\n", "\n"),
    Mutant("崩溃任务无限接管", "ELSIF v_run.takeovers >= p_max_takeovers THEN", "ELSIF false THEN"),
    Mutant(
        "有新进展时不清零接管次数",
        "SET takeovers = 0\n     WHERE",
        "SET takeovers = takeovers\n     WHERE",
    ),
    Mutant(
        "接手已请求取消的任务",
        "IF v_run.cancel_requested_at IS NOT NULL THEN",
        "IF v_run.takeovers < 0 THEN",
    ),
    Mutant(
        "进入等待时忽略取消",
        "IF lock_lease(p_tenant, p_run, p_epoch) THEN\n"
        "        PERFORM end_run(p_tenant, p_run, 'cancelled', p_carried => p_carried);\n"
        "        RETURN 'cancelled';",
        "IF lock_lease(p_tenant, p_run, p_epoch) AND false THEN\n        RETURN 'cancelled';",
    ),
    Mutant(
        "重新排队时忽略取消",
        "IF lock_lease(p_tenant, p_run, p_epoch) THEN\n"
        "        PERFORM end_run(p_tenant, p_run, 'cancelled', p_carried => p_carried);\n"
        "        RETURN;",
        "IF lock_lease(p_tenant, p_run, p_epoch) AND false THEN\n        RETURN;",
    ),
    Mutant(
        "取消引起的错误记为失败",
        "IF lock_lease(p_tenant, p_run, p_epoch) AND p_state = 'failed' THEN",
        "IF lock_lease(p_tenant, p_run, p_epoch) AND false THEN",
    ),
    Mutant(
        "取消后仍可登记新动作",
        "AND r.cancel_requested_at IS NOT NULL) THEN",
        "AND false) THEN",
    ),
    Mutant(
        "取消漏掉刚登记的动作",
        "PERFORM cancel_actions(p_tenant, p_run, p_subject);\n    RETURN v_state;",
        "RETURN v_state;",
    ),
    Mutant(
        "不能取回没有收到应答的任务",
        "WHERE r.state = 'running' AND r.lease_owner = p_claim\n",
        "WHERE false\n",
    ),
    Mutant(
        "取回任务时不核对编号",
        "WHERE r.state = 'running' AND r.lease_owner = p_claim\n",
        "WHERE r.state = 'running' AND r.release_id = ANY (p_releases)\n",
    ),
    Mutant(
        "取回任务时不续租",
        "UPDATE runs r SET lease_until = clock_timestamp() + p_lease\n",
        "UPDATE runs r SET lease_until = r.lease_until\n",
    ),
    Mutant(
        "取回动作时不核对阶段",
        "WHERE a.state = CASE p_mode WHEN 'dispatch' THEN 'dispatching'\n"
        "                                     WHEN 'reconcile' THEN 'unknown' END\n",
        "WHERE a.state IN ('dispatching', 'unknown')\n",
    ),
    Mutant(
        "取回动作时不续租",
        "UPDATE actions a SET lease_until = clock_timestamp() + p_lease\n",
        "UPDATE actions a SET lease_until = a.lease_until\n",
    ),
    Mutant(
        "已离开等待的任务占满定时器名额",
        "AND w.due_at <= clock_timestamp() AND x.state = 'waiting'",
        "AND w.due_at <= clock_timestamp()",
    ),
)


def run_tests(mutant: Mutant | None) -> bool:
    """在临时副本中运行测试。

    Args:
        mutant: 要应用的改动；None 表示不改动，用于确认基线。

    Returns:
        测试全部通过为 True。

    Raises:
        ValueError: 原文不存在或不唯一，说明脚本已变化，需要更新改动定义。
    """
    with tempfile.TemporaryDirectory(prefix="aw-mut-", dir="/tmp") as folder:
        copy = Path(folder)
        for part in (SOURCE, "tests", "tools"):
            shutil.copytree(ROOT / part, copy / part, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "pyproject.toml", copy)
        if mutant:
            scripts = {path: path.read_text("utf-8") for path in copy.rglob("migrations/*.sql")}
            found = [path for path, text in scripts.items() if text.count(mutant.before) == 1]
            if len(found) != 1 or sum(t.count(mutant.before) for t in scripts.values()) != 1:
                raise ValueError(f"原文不唯一: {mutant.name}")
            changed = scripts[found[0]].replace(mutant.before, mutant.after)
            found[0].write_text(changed, encoding="utf-8")
        command = [sys.executable, "-m", "pytest", "-x", "-p", "no:cacheprovider", *TARGETS]
        environment = {**os.environ, "PYTHONPATH": str(copy / SOURCE)}
        done = subprocess.run(command, cwd=copy, env=environment, capture_output=True, check=False)
        return done.returncode == 0


def main() -> int:
    """依次确认基线通过、每个改坏的版本都被发现。

    Returns:
        退出码，全部符合预期时为 0。
    """
    cases: tuple[Mutant | None, ...] = (None, *MUTANTS)
    with ThreadPoolExecutor(PARALLEL) as pool:
        passed = list(pool.map(run_tests, cases))
    missed = [m.name for m, ok in zip(MUTANTS, passed[1:], strict=True) if ok]
    print(f"基线{'通过' if passed[0] else '失败'}；{len(MUTANTS)} 处改动，漏过 {len(missed)} 处")
    print("\n".join(missed), end="\n" if missed else "")
    return 0 if passed[0] and not missed else 1


if __name__ == "__main__":
    sys.exit(main())
