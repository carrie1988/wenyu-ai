"""数据清理：只删除超过期限的数据，写动作账本始终保留。"""

import asyncio
from uuid import uuid4

import psycopg
import pytest
from langgraph.runtime import Runtime

from agentweft.adapters.langgraph import FlowContext
from agentweft.contracts import Mode, Run
from tests.small import (
    Downstream,
    Dsn,
    Text,
    application,
    one_node,
    operate,
    running,
    write_action,
)

# 会随流程登记的写动作。
WRITE = write_action("write.v1")


async def _write_once(state: Text, runtime: Runtime[FlowContext]) -> dict[str, str]:
    """登记一个写动作。

    Args:
        state: 流程状态，内容作为业务键。
        runtime: 运行环境。

    Returns:
        动作编号。
    """
    ticket = await runtime.context.run.propose(WRITE, state)
    return {"text": str(ticket.action_id)}


async def _remember(run: Run, data: Text) -> Text:
    """把输入保存到会话。

    Args:
        run: 运行接口。
        data: 输入。

    Returns:
        输入。
    """
    await run.load_session(Text)
    await run.save_session(data)
    return data


def _count(dsn: str) -> dict[str, int]:
    """统计各类数据的数量。

    Args:
        dsn: 数据库所有者的连接串。

    Returns:
        表名到行数。
    """
    tables = {
        "runs": "agentweft.runs",
        "events": "agentweft.run_events",
        "actions": "agentweft.actions",
        "sessions": "agentweft.sessions",
        "checkpoints": "agentweft_checkpoint.checkpoints",
        "blobs": "agentweft_checkpoint.checkpoint_blobs",
    }
    with psycopg.connect(dsn) as conn:
        return {
            name: len(conn.execute(f"SELECT 1 FROM {table}".encode()).fetchall())  # noqa: S608
            for name, table in tables.items()
        }


def test_only_expired_data_is_pruned(dsn: Dsn) -> None:
    """任务、检查点与会话按各自的期限清理；进行中与期限内的不受影响，动作不会被删除。"""

    async def scenario() -> None:
        """准备一旧一新两个任务与会话，逐类清理。"""
        applications = (
            application("writer", one_node(_write_once), actions=(WRITE,)),
            application("chat", _remember, Mode.INLINE, session=Text),
        )
        async with (
            running(dsn, *applications, connectors=[(WRITE, Downstream())]) as stack,
            stack.client("alice") as client,
        ):
            runs = [await stack.start("alice", "writer", {"text": key}) for key in ("旧", "新")]
            for run_id in runs:
                await stack.wait("alice", run_id)
            sessions = [str(uuid4()) for _ in range(2)]
            for session_id in sessions:
                body = {"input": {"text": "记住"}, "session_id": session_id}
                (await client.post("/v1/apps/chat/invoke", json=body)).raise_for_status()
        with psycopg.connect(dsn("owner"), autocommit=True) as conn:
            conn.execute(
                "UPDATE agentweft.runs SET finished_at = now() - interval '10 days' "
                "WHERE run_id = %s",
                (runs[0],),
            )
            conn.execute(
                "UPDATE agentweft.sessions SET updated_at = now() - interval '10 days' "
                "WHERE session_id = %s",
                (sessions[0],),
            )
        before = _count(dsn("owner"))
        assert await operate(dsn("admin"), "prune", "checkpoints", "--days", "7") == 0
        after = _count(dsn("owner"))
        assert after["checkpoints"] * 2 == before["checkpoints"] > 0
        assert after["blobs"] * 2 == before["blobs"] > 0
        assert await operate(dsn("admin"), "prune", "runs", "--days", "30") == 0
        assert _count(dsn("owner"))["runs"] == 2
        assert await operate(dsn("admin"), "prune", "runs", "--days", "7") == 0
        assert await operate(dsn("admin"), "prune", "sessions", "--days", "7") == 0
        after = _count(dsn("owner"))
        assert (after["runs"], after["sessions"], after["actions"]) == (1, 1, 2)
        assert 0 < after["events"] < before["events"]
        assert await operate(dsn("admin"), "prune", "runs", "--days", "0") == 1

    asyncio.run(scenario())


def test_running_processes_cannot_prune(dsn: Dsn) -> None:
    """接口、Worker 与执行器的账号都不能删除数据。"""
    for role in ("api", "worker", "executor"):
        with psycopg.connect(dsn(role)) as conn, pytest.raises(psycopg.Error) as caught:
            conn.execute("SELECT agentweft.prune_runs(interval '0', 1)")
        assert isinstance(caught.value, psycopg.errors.InsufficientPrivilege)
