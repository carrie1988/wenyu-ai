"""数据库故障期间与恢复之后的行为：重启、断连、只读与没有响应。使用单独的数据库。"""

import asyncio
import time
from typing import Any

import psycopg
import pytest

from agentweft.contracts import EventKind, Mode, Run
from agentweft.storage.database import Database, persist
from agentweft.storage.errors import DatabaseUnavailableError
from agentweft.testing.postgres import LocalPostgres
from tests.small import (
    Downstream,
    Dsn,
    Text,
    action_until,
    application,
    proposing,
    running,
    write_action,
)

# 数据库的启动参数，与测试夹具一致。
_OPTIONS = ("fsync=off", "max_connections=200")


async def _echo(run: Run, data: Text) -> Text:
    """原样返回输入。

    Args:
        run: 运行接口。
        data: 输入。

    Returns:
        输入。
    """
    return data


def _within(seconds: float) -> float:
    """计算截止时刻。

    Args:
        seconds: 从现在开始的秒数。

    Returns:
        事件循环时钟的时刻。
    """
    return asyncio.get_running_loop().time() + seconds


def _as_owner(server: LocalPostgres, *statements: str) -> None:
    """以数据库所有者执行语句，只读模式下也能修改参数。

    Args:
        server: 数据库。
        statements: 语句。
    """
    with psycopg.connect(server.dsn(), autocommit=True) as conn:
        conn.execute("SET default_transaction_read_only = off")
        for statement in statements:
            conn.execute(statement.encode())


def test_unknown_database_errors_are_not_disguised(dsn: Dsn) -> None:
    """不认识的数据库错误说明代码有问题，原样抛出，不把自己当作自己的原因。"""

    async def scenario() -> None:
        """查询不存在的表。"""
        database = Database(dsn("api"))
        await database.open()
        try:
            with pytest.raises(psycopg.errors.UndefinedTable) as caught:
                await database.call("SELECT 1 FROM missing")
            assert caught.value.__cause__ is None
        finally:
            await database.close()

    asyncio.run(scenario())


def test_restart_is_reported_clearly_and_recovers(fragile: LocalPostgres) -> None:
    """数据库停止时返回可重试的错误；恢复后第一次请求就成功，任务照常执行。"""

    async def scenario() -> None:
        """停止并重新启动数据库。"""
        async with (
            running(fragile.fresh(), application("echo", _echo)) as stack,
            stack.client("alice") as client,
        ):
            run_id = await stack.start("alice", "echo", {"text": "前"})
            await stack.wait("alice", run_id)
            await asyncio.gather(*[client.get(f"/v1/runs/{run_id}") for _ in range(30)])
            await asyncio.to_thread(fragile.stop)
            reply = await client.get(f"/v1/runs/{run_id}")
            error = reply.json()["error"]
            assert (reply.status_code, error["retryable"]) == (503, True)
            await asyncio.to_thread(fragile.start, *_OPTIONS)
            replies = [await client.get(f"/v1/runs/{run_id}") for _ in range(20)]
            assert {item.status_code for item in replies} == {200}
            again = await stack.start("alice", "echo", {"text": "后"})
            assert (await stack.wait("alice", again))["output"] == {"text": "后"}

    asyncio.run(scenario())


def test_recovery_does_not_lag_behind_a_long_outage(fragile: LocalPostgres) -> None:
    """中断时间超过重连期限后，数据库一恢复就能使用，不会因为重连间隔翻倍而继续等待。"""

    async def scenario() -> None:
        """使用较短的时限缩短测试。默认的重连间隔会使恢复推迟到第 7 秒，这里最多等到第 6 秒。"""
        database = Database(fragile.dsn(name="template1"), max_connections=1, response_s=0.5)
        await database.open()
        try:
            await asyncio.to_thread(fragile.stop)
            outage_ends = time.monotonic() + 3.2
            while time.monotonic() < outage_ends:
                with pytest.raises(DatabaseUnavailableError):
                    await database.call("SELECT 1")
                await asyncio.sleep(0.1)
            await asyncio.to_thread(fragile.start, *_OPTIONS)
            assert await persist(lambda: database.call("SELECT 1 AS one"), _within(1.6))
        finally:
            await database.close()

    asyncio.run(scenario())


def test_outage_does_not_take_short_requests_out_of_service(fragile: LocalPostgres) -> None:
    """数据库停止时进程仍然就绪并报告原因，不依赖数据库的短请求照常返回。"""

    async def scenario() -> None:
        """停止数据库后访问检查接口与短请求。"""
        async with (
            running(fragile.fresh(), application("echo", _echo, Mode.INLINE)) as stack,
            stack.client("alice") as client,
        ):
            assert (await client.get("/readyz")).json() == {"status": "ok", "database": "ok"}
            await asyncio.to_thread(fragile.stop)
            ready = await client.get("/readyz")
            assert (ready.status_code, ready.json()["database"]) == (200, "unavailable")
            assert (await client.get("/healthz")).status_code == 200
            reply = await client.post("/v1/apps/echo/invoke", json={"input": {"text": "好"}})
            assert reply.json()["output"] == {"text": "好"}
            await asyncio.to_thread(fragile.start, *_OPTIONS)

    asyncio.run(scenario())


def test_disconnect_while_finishing_does_not_repeat_the_work(fragile: LocalPostgres) -> None:
    """写回结果时连接断开，只重试写回：业务代码执行一次，最后的输出不丢失。"""
    calls = 0

    async def handler(run: Run, data: Text) -> Text:
        """输出最后一段文字后断开全部 Worker 连接。"""
        nonlocal calls
        calls += 1
        await run.publish(EventKind.PROGRESS, {"text": "最后一步"})
        await asyncio.to_thread(
            _as_owner,
            fragile,
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = 'dev_worker'",
        )
        return data

    async def scenario() -> None:
        """执行一次并核对事件。"""
        dsn = fragile.fresh()
        async with running(dsn, application("echo", handler)) as stack:
            done = await stack.wait("alice", await stack.start("alice", "echo", {"text": "好"}))
            assert (done["state"], done["output"], calls) == ("succeeded", {"text": "好"}, 1)
        with psycopg.connect(dsn("owner")) as conn:
            kinds = conn.execute("SELECT kind FROM agentweft.run_events ORDER BY seq").fetchall()
        assert [kind for (kind,) in kinds][-2:] == ["progress", "run.succeeded"]

    asyncio.run(scenario())


def test_read_only_period_after_failover_stops_nothing(fragile: LocalPostgres) -> None:
    """主备切换期间连到只读节点，恢复可写后领取、执行与提交都自动继续。"""
    action = write_action("write.v1")
    reload = "SELECT pg_reload_conf()"

    async def scenario() -> None:
        """切换到只读，等各后台循环都遇到错误后恢复。"""
        downstream = Downstream()
        writer = application("writer", proposing(action), actions=(action,))
        async with (
            running(fragile.fresh(), writer, connectors=[(action, downstream)]) as stack,
            stack.client("alice") as client,
        ):
            _as_owner(fragile, "ALTER SYSTEM SET default_transaction_read_only = on", reload)
            await asyncio.sleep(1.5)
            refused = await client.post(
                "/v1/apps/writer/runs",
                json={"input": {"text": "write.v1 a"}},
                headers={"Idempotency-Key": "read-only-1"},
            )
            assert (refused.status_code, refused.json()["error"]["retryable"]) == (503, True)
            _as_owner(fragile, "ALTER SYSTEM RESET default_transaction_read_only", reload)
            await stack.wait("alice", await stack.start("alice", "writer", {"text": "write.v1 a"}))
            await asyncio.wait_for(downstream.received.wait(), 10)
            assert len(downstream.submitted) == 1

    asyncio.run(scenario())


def test_work_stops_when_the_lease_cannot_be_renewed(fragile: LocalPostgres) -> None:
    """数据库没有响应时，业务代码在租约到期前后停止，不会与接手的执行者同时运行。"""
    stopped_after: list[float] = []

    async def scenario() -> None:
        """锁住任务行，使续租一直等待。"""
        dsn = fragile.fresh()
        entered = asyncio.Event()

        async def handler(run: Run, data: Text) -> Text:
            """第一次一直执行到被中止，第二次立即完成。"""
            started = time.monotonic()
            if entered.is_set():
                return data
            entered.set()
            try:
                await asyncio.sleep(60)
            finally:
                stopped_after.append(time.monotonic() - started)
            return data

        async with running(dsn, application("echo", handler), lease_s=1.5) as stack:
            run_id = await stack.start("alice", "echo", {"text": "好"})
            await asyncio.wait_for(entered.wait(), 5)
            async with await psycopg.AsyncConnection.connect(dsn("owner")) as conn:
                await conn.execute("SELECT 1 FROM agentweft.runs FOR UPDATE")
                await asyncio.sleep(2.5)
            assert stopped_after and stopped_after[0] < 2.0
            assert (await stack.wait("alice", run_id))["output"] == {"text": "好"}

    asyncio.run(scenario())


@pytest.fixture
def lost_claims(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """第一次领到任务与第一次领到写动作时，领取已经提交，应答却没有送达。

    Args:
        monkeypatch: 替换工具。

    Returns:
        已经丢失的应答。
    """
    answer, lost = Database.call, list[str]()

    async def call(self: Database, statement: Any, *args: object) -> list[dict[str, Any]]:
        """执行语句，丢弃第一次有结果的领取。"""
        rows = await answer(self, statement, *args)
        kind = next((name for name in ("claim_run", "claim_action") if name in statement), None)
        if kind and rows and kind not in lost:
            lost.append(kind)
            raise DatabaseUnavailableError
        return rows

    monkeypatch.setattr(Database, "call", call)
    return lost


def test_lost_claim_reply_does_not_delay_the_work(dsn: Dsn, lost_claims: list[str]) -> None:
    """领取的应答丢失后立即取回，不等租约到期；写动作没有发出过，因此不算结果不明。"""

    async def scenario() -> None:
        """租约 30 秒，但任务与写动作都应在 10 秒内完成。"""
        downstream, action = Downstream(), write_action("demo.write.v1")
        app = application("demo", proposing(action), actions=(action,))
        async with running(dsn, app, connectors=[(action, downstream)]) as stack:
            run_id = await stack.start("alice", "demo", {"text": "demo.write.v1 k"})
            run = await stack.wait("alice", run_id, timeout_s=10)
            found = await action_until(stack, run["output"]["text"], "succeeded")
        assert lost_claims == ["claim_run", "claim_action"]
        assert [item["kind"] for item in found["history"]].count("dispatch") == 1
        assert "unknown" not in [item["kind"] for item in found["history"]]
        assert len(downstream.submitted) == 1

    asyncio.run(scenario())
