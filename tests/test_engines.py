"""执行引擎的契约测试。升级 LangGraph 或 Deep Agents 前必须全部通过。"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

import psycopg
import pytest
from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from agentweft.adapters.checkpoint import CHECKPOINT_SCHEMA, FencedCheckpointSaver
from agentweft.storage.database import Database
from agentweft.storage.errors import DatabaseUnavailableError, LeaseLostError
from tests.kernel import Kernel

# 会写入检查点的上游方法。围栏必须覆盖或禁用每一个。
WRITE_METHODS = {
    "aput",
    "aput_writes",
    "adelete_thread",
    "adelete_for_runs",
    "acopy_thread",
    "aprune",
}
# 只读或纯计算的上游方法。
READ_METHODS = {
    "aget",
    "aget_tuple",
    "alist",
    "aget_delta_channel_history",
    "aget_transcript",
    "get_next_version",
    "with_allowlist",
}


@dataclass
class Secret:
    """运行上下文，模拟内核注入的身份信息。

    Attributes:
        token: 不允许出现在检查点中的内容。
    """

    token: str


class State(TypedDict, total=False):
    """测试流程的状态。

    Attributes:
        owner: 最后写入结果的执行者。
        first: 第一个等待的恢复值。
        second: 第二个等待的恢复值。
    """

    owner: str
    first: str
    second: str


def with_database(kernel: Kernel, scenario: Callable[[Database], Awaitable[None]]) -> None:
    """以 Worker 账号打开数据库并运行一个异步场景。

    Args:
        kernel: 内核访问对象。
        scenario: 使用数据库的场景。
    """

    async def main() -> None:
        """打开数据库并执行场景。"""
        database = Database(kernel.database.dsn("dev_worker"), search_path=CHECKPOINT_SCHEMA)
        await database.open()
        try:
            await scenario(database)
        finally:
            await database.close()

    asyncio.run(main())


def test_every_upstream_write_method_is_fenced() -> None:
    """上游新增检查点方法时失败，提醒先判断它是否会绕过围栏。"""
    methods = {
        name
        for name in dir(BaseCheckpointSaver)
        if callable(getattr(BaseCheckpointSaver, name)) and not name.startswith("_")
    }
    # 同步方法与异步方法成对出现，线上只使用异步接口。
    asynchronous = {name for name in methods if f"a{name}" not in methods}
    assert asynchronous == WRITE_METHODS | READ_METHODS
    assert set(vars(FencedCheckpointSaver)) >= WRITE_METHODS


def test_stale_worker_cannot_overwrite_checkpoint(kernel: Kernel) -> None:
    """失租的旧执行者恢复后写检查点被拒绝，新执行者的结果保持不变。"""
    kernel.accept("k")
    stale = kernel.claim("old", lease="1 s")
    assert stale is not None

    def graph(saver: FencedCheckpointSaver, owner: str, gate: asyncio.Event | None = None) -> Any:
        """构造两个节点的流程，第一个节点可以停在中途。"""

        async def work(state: State) -> State:
            """等待放行后写入执行者名称。"""
            if gate:
                await gate.wait()
            return {"owner": owner}

        async def done(state: State) -> State:
            """不改变状态，只产生第二个检查点。"""
            return {}

        builder = StateGraph(State)
        builder.add_node("work", work)
        builder.add_node("done", done)
        builder.add_edge(START, "work")
        builder.add_edge("work", "done")
        builder.add_edge("done", END)
        return builder.compile(checkpointer=saver)

    async def scenario(database: Database) -> None:
        """旧执行者停在节点中，新执行者接管并完成，随后放行旧执行者。"""
        config = {"configurable": {"thread_id": str(stale[0])}}
        gate = asyncio.Event()
        old = graph(FencedCheckpointSaver(database, kernel.tenant, *stale), "old", gate)
        blocked = asyncio.create_task(old.ainvoke({}, config, durability="sync"))
        await asyncio.sleep(1.1)
        current = kernel.claim("new")
        assert current and current[1] == stale[1] + 1
        new = graph(FencedCheckpointSaver(database, kernel.tenant, *current), "new")
        await new.ainvoke(None, config, durability="sync")
        gate.set()
        with pytest.raises(LeaseLostError):
            await blocked
        assert (await new.aget_state(config)).values["owner"] == "new"

    with_database(kernel, scenario)


def test_reading_a_checkpoint_has_a_time_limit(kernel: Kernel) -> None:
    """数据库没有应答时，读取检查点按时报告数据库不可用，任务才能重试，而不是等到总时限用完。"""
    run = kernel.running()

    async def scenario() -> None:
        """锁住检查点表，使读取一直等待。"""
        database = Database(
            kernel.database.dsn("dev_worker"), search_path=CHECKPOINT_SCHEMA, response_s=0.3
        )
        await database.open()
        saver = FencedCheckpointSaver(database, kernel.tenant, *run)
        config: Any = {"configurable": {"thread_id": str(run[0]), "checkpoint_ns": ""}}
        try:
            with pytest.raises(DatabaseUnavailableError):
                await asyncio.wait_for(saver.aget_tuple(config), 3)
            with pytest.raises(DatabaseUnavailableError):
                await asyncio.wait_for(anext(saver.alist(config)), 3)
        finally:
            await database.close()

    with kernel.connection("aw_owner") as connection, connection.transaction():
        connection.execute("LOCK TABLE agentweft_checkpoint.checkpoints")
        asyncio.run(scenario())


def test_slow_reader_of_history_is_not_cut_off(kernel: Kernel) -> None:
    """逐个处理历史检查点时，处理时间不计入数据库时限，也不占住连接。"""
    run = kernel.running()

    async def done(state: State) -> State:
        """不改变状态。"""
        return {}

    async def scenario(database: Database) -> None:
        """每处理一个检查点都超过数据库时限。"""
        saver = FencedCheckpointSaver(database, kernel.tenant, *run)
        flow = StateGraph(State)
        flow.add_node("done", done)
        flow.add_edge(START, "done")
        graph = flow.compile(checkpointer=saver)
        config: Any = {"configurable": {"thread_id": str(run[0])}}
        await graph.ainvoke({"owner": "me"}, config, durability="sync")
        database.response_s = 0.2
        seen = 0
        async for _ in graph.aget_state_history(config):
            await asyncio.sleep(0.3)
            seen += 1
        assert seen == 3

    with_database(kernel, scenario)


def test_node_that_keeps_crashing_is_stopped(kernel: Kernel) -> None:
    """节点反复使进程崩溃时任务最终失败：从检查点继续本身不算新进展。"""
    run_id, _ = kernel.accept("k")
    entries = 0

    async def crash_once(database: Database, run: tuple[uuid.UUID, int]) -> None:
        """进入节点后中断执行，模拟进程被杀死。"""
        entered = asyncio.Event()

        async def work(state: State) -> State:
            """标记已进入，然后一直不返回。"""
            nonlocal entries
            entries += 1
            entered.set()
            await asyncio.sleep(60)
            return {}

        builder = StateGraph(State)
        builder.add_node("work", work)
        builder.add_edge(START, "work")
        graph: Any = builder.compile(
            checkpointer=FencedCheckpointSaver(database, kernel.tenant, *run)
        )
        config = {"configurable": {"thread_id": str(run[0])}}
        first = entries == 0
        attempt = asyncio.create_task(
            graph.ainvoke({"owner": "x"} if first else None, config, durability="sync")
        )
        await asyncio.wait_for(entered.wait(), 5)
        attempt.cancel()
        await asyncio.gather(attempt, return_exceptions=True)

    async def scenario(database: Database) -> None:
        """每次崩溃后让租约过期，由下一个执行者接管。"""
        while run := kernel.claim():
            await crash_once(database, run)
            kernel.owner("UPDATE agentweft.runs SET lease_until = now() WHERE run_id = %s", run_id)

    with_database(kernel, scenario)
    assert entries == 6
    assert kernel.run_state(run_id) == "failed"


def test_waits_resume_separately_and_context_stays_out_of_storage(kernel: Kernel) -> None:
    """并行的两个等待可以按编号分别恢复，运行上下文中的身份信息不写入数据库。"""
    run = kernel.running()
    token = f"token-{uuid.uuid4().hex}"

    def waiting(field: str) -> Any:
        """生成一个等待节点。"""

        def node(state: State, runtime: Runtime[Secret]) -> State:
            """核对上下文可用，然后等待恢复值。"""
            assert runtime.context.token == token
            return {field: interrupt({"kind": "input", "field": field})}  # type: ignore[misc]

        return node

    async def scenario(database: Database) -> None:
        """先恢复一个等待，确认另一个仍在，再恢复另一个。"""
        builder = StateGraph(State, context_schema=Secret)
        for field in ("first", "second"):
            builder.add_node(f"wait_{field}", waiting(field))
            builder.add_edge(START, f"wait_{field}")
            builder.add_edge(f"wait_{field}", END)
        graph: Any = builder.compile(
            checkpointer=FencedCheckpointSaver(database, kernel.tenant, *run)
        )
        config = {"configurable": {"thread_id": str(run[0])}}
        options = {"context": Secret(token), "durability": "sync"}
        result = await graph.ainvoke({}, config, **options)
        waits = {item.value["field"]: item.id for item in result["__interrupt__"]}
        result = await graph.ainvoke(Command(resume={waits["first"]: "1"}), config, **options)
        assert [item.id for item in result["__interrupt__"]] == [waits["second"]]
        result = await graph.ainvoke(Command(resume={waits["second"]: "2"}), config, **options)
        assert (result["first"], result["second"]) == ("1", "2")

    with_database(kernel, scenario)
    for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
        rows = kernel.owner(f"SELECT t::text FROM {CHECKPOINT_SCHEMA}.{table} t")  # noqa: S608
        assert rows
        assert token.encode().hex() not in str(rows) and token not in str(rows)


def test_worker_cannot_delete_checkpoints(kernel: Kernel) -> None:
    """Worker 账号没有删除权限，即使误用上游的清理方法也不会生效。"""
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        kernel.query("dev_worker", f"DELETE FROM {CHECKPOINT_SCHEMA}.checkpoints")  # noqa: S608


class RecordingModel(GenericFakeChatModel):
    """记录模型实际看到的工具，然后直接结束。

    Attributes:
        provider: 模型供应方名称，Deep Agents 据此匹配收紧配置。
    """

    provider: str

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "RecordingModel":
        """记录工具名称。

        Args:
            tools: Deep Agents 准备交给模型的工具。
            kwargs: 其他绑定参数，忽略。

        Returns:
            模型自身。
        """
        seen.append({getattr(item, "name", None) or item["name"] for item in tools})
        return self

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        """返回模型标识。

        Args:
            stop: 停止词，忽略。
            kwargs: 其他参数，忽略。

        Returns:
            供应方与模型名称。
        """
        return {"ls_provider": self.provider, "ls_model_name": "probe", "ls_model_type": "chat"}


# 每次绑定时模型看到的工具名称。
seen: list[set[str]] = []


def test_agent_sees_only_declared_tools() -> None:
    """默认会附带文件与委派工具；用公开的 HarnessProfile 收紧后，模型只能看到业务工具。"""

    @tool
    def read_record(record_id: str) -> str:
        """读取一条记录。"""
        return record_id

    def visible(provider: str) -> set[str]:
        """以指定供应方创建并运行一次 Agent，返回模型看到的工具。"""
        seen.clear()
        model = RecordingModel(messages=iter([AIMessage("完成")]), provider=provider)
        agent: Any = create_deep_agent(model=model, tools=[read_record])
        agent.invoke({"messages": [("user", "你好")]})
        return seen[-1]

    default = visible("aw_default")
    assert default > {"read_record"}, "上游默认工具有变化，需要重新评估收紧方式"
    register_harness_profile(
        "aw_restricted",
        HarnessProfile(
            excluded_tools=frozenset(default - {"read_record"}),
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )
    assert visible("aw_restricted") == {"read_record"}
