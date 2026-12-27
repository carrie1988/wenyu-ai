"""验证“租约代次与检查点同事务校验”可行。仅使用临时 PostgreSQL 和私有 Unix 套接字。

对照组使用原生 AsyncPostgresSaver，实验组使用只依赖公开接口的围栏包装。
场景：旧执行者 A 在节点执行中失租，B 接管并推进到完成，随后 A 恢复并继续写回。
"""

import asyncio
import os
import statistics as st
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

import psycopg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

PG = Path(sys.argv[1]).resolve()


class LeaseLost(Exception):
    """当前执行者的代次已失效。"""


class FencedSaver(AsyncPostgresSaver):
    """写检查点前在同一事务内锁定运行行并核对代次；读路径沿用上游实现。"""

    def __init__(self, pool, run_id, epoch):
        super().__init__(pool)
        self.pool, self.run_id, self.epoch = pool, run_id, epoch

    async def _fenced(self, method, *args):
        async with self.pool.connection() as conn, conn.transaction():
            row = await (
                await conn.execute(
                    "SELECT 1 FROM runs WHERE run_id=%s AND lease_epoch=%s "
                    "AND lease_until > clock_timestamp() FOR SHARE",
                    (self.run_id, self.epoch),
                )
            ).fetchone()
            if row is None:
                raise LeaseLost
            return await getattr(AsyncPostgresSaver(conn), method)(*args)

    async def aput(self, *args):
        return await self._fenced("aput", *args)

    async def aput_writes(self, *args):
        return await self._fenced("aput_writes", *args)


class State(TypedDict, total=False):
    owner: str
    result: str


def build(saver, owner, gate=None):
    async def prepare(state):
        return {"owner": owner}

    async def work(state):
        if gate:
            gate["entered"].set()
            await gate["resume"].wait()
        return {"result": f"written-by-{owner}"}

    async def finish(state):
        return {"owner": owner}

    g = StateGraph(State)
    for name, node in (("prepare", prepare), ("work", work), ("finish", finish)):
        g.add_node(name, node)
    g.add_edge(START, "prepare")
    g.add_edge("prepare", "work")
    g.add_edge("work", "finish")
    g.add_edge("finish", END)
    return g.compile(checkpointer=saver)


@contextmanager
def private_db():
    with tempfile.TemporaryDirectory(prefix="wyfence-", dir="/tmp") as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
        db = Path(tmp) / "pg"
        quiet = {"env": env, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        subprocess.run([PG / "initdb", "-D", db, "-U", "t", "--no-locale", "-E", "UTF8", "--auth-local=trust", "--auth-host=reject"], check=True, **quiet)
        proc = subprocess.Popen([PG / "postgres", "-D", db, "-k", tmp, "-c", "listen_addresses=", "-c", "unix_socket_permissions=0700"], **quiet)
        dsn = f"host={tmp} user=t dbname=postgres connect_timeout=3"
        try:
            for _ in range(200):
                try:
                    psycopg.connect(dsn).close()
                    break
                except psycopg.OperationalError:
                    time.sleep(0.05)
            yield dsn
        finally:
            proc.terminate()
            proc.wait(20)


async def claim(pool, run_id, expect_expired=False):
    async with pool.connection() as c:
        if expect_expired:
            await c.execute("UPDATE runs SET lease_until=clock_timestamp()-interval '1 s' WHERE run_id=%s", (run_id,))
        row = await (await c.execute(
            "UPDATE runs SET lease_epoch=lease_epoch+1, lease_until=clock_timestamp()+interval '30 s' "
            "WHERE run_id=%s AND (lease_until IS NULL OR lease_until<=clock_timestamp()) RETURNING lease_epoch", (run_id,))).fetchone()
        return row["lease_epoch"]


async def scenario(pool, run_id, fenced):
    async with pool.connection() as c:
        await c.execute("INSERT INTO runs(run_id,lease_epoch) VALUES(%s,0)", (run_id,))
    saver = (lambda epoch: FencedSaver(pool, run_id, epoch)) if fenced else (lambda epoch: AsyncPostgresSaver(pool))
    config = {"configurable": {"thread_id": run_id}}
    gate = {"entered": asyncio.Event(), "resume": asyncio.Event()}
    a = build(saver(await claim(pool, run_id)), "A", gate)
    stale = asyncio.create_task(a.ainvoke({}, config, durability="sync"))
    await gate["entered"].wait()
    b = build(saver(await claim(pool, run_id, expect_expired=True)), "B")
    await b.ainvoke(None, config, durability="sync")
    before = (await b.aget_state(config)).values
    gate["resume"].set()
    try:
        await stale
        outcome = "旧执行者写回成功"
    except LeaseLost:
        outcome = "旧执行者被拒绝 LeaseLost"
    after = (await b.aget_state(config)).values
    print(("围栏" if fenced else "原生"), "| B 完成后:", before, "|", outcome, "| 最终权威状态:", after)
    return before == after


async def main(dsn):
    async with AsyncConnectionPool(dsn, min_size=4, max_size=8, kwargs={"autocommit": True, "row_factory": dict_row}) as pool:
        await AsyncPostgresSaver(pool).setup()
        async with pool.connection() as c:
            await c.execute("CREATE TABLE runs(run_id text PRIMARY KEY, lease_epoch bigint NOT NULL, lease_until timestamptz)")
        native_safe = await scenario(pool, "native", False)
        fenced_safe = await scenario(pool, "fenced", True)
        print("原生保持 B 的结果:", native_safe, "| 围栏保持 B 的结果:", fenced_safe)
        await cost_block(pool, False, 99)  # 预热，不计入结果
        plain, fence = [], []
        for block in range(4):
            order = (False, True) if block % 2 == 0 else (True, False)
            for f in order:
                run = await cost_block(pool, f, block)
                (fence if f else plain).extend(run)
        print(f"三节点图同步落盘 P50 ms: 原生 {st.median(plain):.2f} 围栏 {st.median(fence):.2f}; n={len(plain)}/{len(fence)}")
        assert fenced_safe


async def cost_block(pool, fenced, block):
    run_id = f"cost-{fenced}-{block}"
    async with pool.connection() as c:
        await c.execute("INSERT INTO runs(run_id,lease_epoch) VALUES(%s,0)", (run_id,))
    epoch = await claim(pool, run_id)
    graph = build(FencedSaver(pool, run_id, epoch) if fenced else AsyncPostgresSaver(pool), "C")
    spent = []
    for i in range(60):
        t = time.perf_counter()
        await graph.ainvoke({}, {"configurable": {"thread_id": f"{run_id}-{i}"}}, durability="sync")
        spent.append((time.perf_counter() - t) * 1000)
    return spent


with private_db() as dsn:
    asyncio.run(main(dsn))
