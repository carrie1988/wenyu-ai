"""测量用 PostgreSQL 直接做任务队列的吞吐与延迟。用法: python -m docs.evidence.queue_bench

场景：60 个应用实例积压 15 万个排队任务，另有 20 万条已完成的历史任务；
16 个执行者循环“领取 → 写两条事件 → 完成”。使用独立临时数据库，开启落盘。
测量期内积压不会清空；若清空则结果无效并报错退出。
"""

import shutil
import statistics as st
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg

from tools.localpg import LocalPostgres

WORKERS, SECONDS, BACKLOG = 16, 8, 150_000
SEED = f"""
INSERT INTO agentweft.releases VALUES ('r', 'demo', '{{}}', 'd');
INSERT INTO agentweft.app_instances (tenant_id, instance_id, release_id, max_running, max_queued)
SELECT 't' || i, 'main', 'r', 50, 100000 FROM generate_series(1, 60) i;
INSERT INTO agentweft.runs (tenant_id, instance_id, release_id, config_version, subject_id,
    auth_ref, request_key, input, input_digest, state, output, finished_at)
SELECT 't' || (i % 60 + 1), 'main', 'r', 1, 'u', 'a', 'h' || i, '{{}}', 'd', 'succeeded', '{{}}', now()
  FROM generate_series(1, 200000) i;
INSERT INTO agentweft.runs (tenant_id, instance_id, release_id, config_version, subject_id,
    auth_ref, request_key, input, input_digest)
SELECT 't' || (i % 60 + 1), 'main', 'r', 1, 'u', 'a', 'q' || i, '{{}}', 'd'
  FROM generate_series(1, {BACKLOG}) i;
ANALYZE;
"""


def work(dsn: str, name: str, until: float) -> tuple[list[float], list[float], int]:
    """循环处理任务，返回领取耗时、整轮耗时与未领到的次数。"""
    claims, rounds, misses = [], [], 0
    with psycopg.connect(dsn, autocommit=True) as conn:
        while time.monotonic() < until:
            start = time.perf_counter()
            row = conn.execute(
                "SELECT * FROM agentweft.claim_run(%s, '{r}', '30 s')", (name,)
            ).fetchone()
            if row is None:
                misses += 1
                continue
            claims.append((time.perf_counter() - start) * 1000)
            conn.execute(
                "SELECT agentweft.append_events(%s, %s, %s, "
                '\'[{"kind":"progress","payload":{}},{"kind":"progress","payload":{}}]\')',
                row,
            )
            conn.execute("SELECT agentweft.finish_run(%s, %s, %s, 'succeeded', '{}', NULL)", row)
            rounds.append((time.perf_counter() - start) * 1000)
    return claims, rounds, misses


def main() -> None:
    """准备数据、并发执行并输出结果。"""
    root = Path(tempfile.mkdtemp(prefix="aw-bench-", dir="/tmp"))
    server = LocalPostgres(root)
    try:
        server.start("shared_buffers=512MB")
        server.migrate()
        with psycopg.connect(server.dsn(), autocommit=True) as conn:
            conn.execute(SEED)
        until = time.monotonic() + SECONDS
        with ThreadPoolExecutor(WORKERS) as pool:
            jobs = [pool.submit(work, server.dsn("dev_worker"), f"w{i}", until) for i in range(WORKERS)]
            results = [job.result() for job in jobs]
        claims = [x for r in results for x in r[0]]
        if len(claims) >= BACKLOG:
            raise SystemExit("积压在测量期内清空，结果无效；请加大 BACKLOG")
        rounds = [x for r in results for x in r[1]]
        for label, values in (("领取", claims), ("整轮", rounds)):
            cuts = st.quantiles(values, n=100)
            print(f"{label} P50 {cuts[49]:.1f} ms  P95 {cuts[94]:.1f} ms  P99 {cuts[98]:.1f} ms")
        misses = sum(r[2] for r in results)
        print(f"完成 {len(rounds)} 个任务，{len(rounds) / SECONDS:.0f} 个/秒；空领取 {misses} 次")
    finally:
        server.stop()
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
