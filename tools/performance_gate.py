"""性能门禁：在同一台机器上交替测量对比版本与当前代码，任何一项明显变慢即不通过。

绝对数值随机器与负载变化，不能作为判据；交替测量并各取最好的一次，可以排除大部分干扰。

用法: python -m tools.performance_gate [对比版本，默认 main]
退出码: 0 通过，1 有指标变慢，2 无法测量。
"""

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

import psycopg

from agentweft.testing.postgres import LOGINS, LocalPostgres

# 仓库根目录。
ROOT = Path(__file__).resolve().parents[1]
# 框架源码目录。
SOURCE = "packages/agentweft/src"
# 允许变慢的比例。同一份代码重复测量时，最好值的差异在 12% 以内。
TOLERANCE = 0.15
# 每个版本的测量轮数。
ROUNDS = 3
# macOS 默认的落盘方式不会真正写到磁盘，会掩盖提交次数过多的问题。
_DURABLE = ("wal_sync_method=fsync_writethrough",) if sys.platform == "darwin" else ()


@dataclass(frozen=True, slots=True)
class Version:
    """一个被测量的版本，使用自己的数据库。

    Attributes:
        source: 框架源码目录。
        server: 数据库。
    """

    source: Path
    server: LocalPostgres

    def run(self, *arguments: str, dsn: str = "") -> str:
        """用本版本的框架执行一个 Python 模块。

        Args:
            arguments: 模块与参数。
            dsn: 框架命令使用的连接串。

        Returns:
            标准输出。

        Raises:
            RuntimeError: 执行失败。
        """
        path = os.pathsep.join([str(self.source), str(ROOT)])
        done = subprocess.run(
            [sys.executable, "-m", *arguments],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": path, "AGENTWEFT_DSN": dsn},
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(f"{self.source} 执行 {arguments[0]} 失败:\n{done.stderr[-2000:]}")
        return done.stdout

    def prepare(self) -> None:
        """启动数据库，执行本版本自己的迁移，再复制一份不等待写盘的数据库。"""
        self.server.start("max_connections=100", *_DURABLE)
        self.run("agentweft", "migrate", dsn=self.server.dsn())
        self.server.create_accounts()
        self.server.clone("fast")
        with psycopg.connect(self.server.dsn(), autocommit=True) as conn:
            conn.execute("ALTER DATABASE fast SET synchronous_commit = off")

    def measure(self) -> dict[str, float]:
        """测量一轮。

        Returns:
            指标名称到耗时，单位毫秒。
        """
        databases = {
            kind: {role: self.server.dsn(login, name) for role, login in LOGINS.items()}
            for kind, name in (("durable", "postgres"), ("fast", "fast"))
        }
        output = self.run("tools.performance_load", json.dumps(databases))
        results: dict[str, float] = json.loads(output)
        return results


def export(revision: str, target: Path) -> None:
    """取出某个版本的框架源码。

    Args:
        revision: 版本。
        target: 目标目录。
    """
    archive = subprocess.run(
        ["/usr/bin/git", "archive", revision, SOURCE], cwd=ROOT, capture_output=True, check=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(target, filter="data")


def slower(before: dict[str, float], after: dict[str, float]) -> list[str]:
    """打印对比并找出变慢的指标。

    Args:
        before: 对比版本各指标的最好值。
        after: 当前代码各指标的最好值。

    Returns:
        超出容差的指标名称。
    """
    found = []
    print("  对比版本      当前      变化  指标（毫秒，越小越好）")
    for name, reference in before.items():
        change = after[name] / reference - 1
        failed = change > TOLERANCE
        mark = "  ← 不通过" if failed else ""
        print(f"{reference:10.3f} {after[name]:9.3f} {change:+9.1%}  {name}{mark}")
        found += [name] if failed else []
    return found


def compare(revision: str) -> list[str]:
    """测量两个版本。

    Args:
        revision: 对比版本。

    Returns:
        变慢的指标名称。
    """
    root = Path(tempfile.mkdtemp(prefix="aw-perf-", dir="/tmp"))
    export(revision, root)
    versions = [
        Version(root / SOURCE, LocalPostgres(root / "a")),
        Version(ROOT / SOURCE, LocalPostgres(root / "b")),
    ]
    try:
        for version in versions:
            version.prepare()
        rounds = [[version.measure() for version in versions] for _ in range(ROUNDS)]
    finally:
        for version in versions:
            version.server.stop()
        shutil.rmtree(root)
    before, after = (
        {name: min(results[side][name] for results in rounds) for name in rounds[0][side]}
        for side in (0, 1)
    )
    return slower(before, after)


def main() -> int:
    """执行门禁。

    Returns:
        退出码。
    """
    parser = argparse.ArgumentParser(description="性能门禁")
    parser.add_argument("revision", nargs="?", default="main", help="对比版本")
    try:
        found = compare(parser.parse_args().revision)
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"无法测量: {error}", file=sys.stderr)
        return 2
    if found:
        print(f"性能门禁不通过: {len(found)} 项变慢超过 {TOLERANCE:.0%}。机器繁忙时可以重测一次。")
        return 1
    print("性能门禁通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
