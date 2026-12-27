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
TARGETS = ("tests/test_runs.py", "tests/test_actions.py")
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
    Mutant("允许自批", "AND NOT v_approval.allow_self)", "AND false)"),
    Mutant("审批不核对摘要", "OR v_approval.params_digest <> p_digest\n", "\n"),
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
    Mutant("崩溃任务无限接管", "IF v_run.takeovers >= p_max_takeovers THEN", "IF false THEN"),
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
