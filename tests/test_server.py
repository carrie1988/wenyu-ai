"""HTTP 接口：身份与可见性、错误码、事件续读、流式响应、工具网关、Skill 与反馈。"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypedDict, cast
from uuid import uuid4

import httpx2
from httpx_sse import EventSource
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel

from agentweft.adapters.langgraph import FlowContext, checkpoints, run_graph, wait_until
from agentweft.contracts import (
    AgentWeftError,
    Application,
    Budget,
    ErrorCode,
    Mode,
    ModelReply,
    ModelRequest,
    Phase,
    Run,
)
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.services import Platform
from agentweft.server.app import create_app
from agentweft.testing import Stack, Users
from tests.notices import Notices, publish
from tests.serving import connect, listening

# 由角色得出连接串。
type Dsn = Callable[[str], str]
# 事件流断开后续读的次数，与验收目标 K12 一致。
_RECONNECTS = 200


def _question(text: str = "x") -> dict[str, Any]:
    """生成公告问答的请求体。

    Args:
        text: 问题。

    Returns:
        请求体，使用新的会话。
    """
    return {"input": {"text": text}, "session_id": str(uuid4())}


def _strict(stack: Stack) -> None:
    """让接口进程不缓存权限并频繁检查，使撤权立即可见。

    Args:
        stack: 框架进程。
    """
    app: Any = stack.transport.app
    services = app.state.backend.services
    services.access.ttl_s = 0.0
    services.feed.poll_s = 0.1


def test_runs_are_visible_to_owner_and_operators_only(dsn: Dsn) -> None:
    """未登录为 401；他人的任务与写动作表现为不存在；运维可以查看。"""

    async def scenario() -> None:
        """由不同的人查看同一个任务。"""
        notices = Notices()
        async with notices.stack(dsn) as stack:
            run_id, action_id = await publish(notices, stack)
            expected = {"alice": 200, "bob": 404, "ops": 200, "stranger": 401}
            for path in (f"/v1/runs/{run_id}", f"/v1/actions/{action_id}"):
                for user, status in expected.items():
                    async with stack.client(user) as client:
                        reply = await client.get(path)
                    assert reply.status_code == status, (path, user)
                    assert len(reply.headers["X-Trace-Id"]) == 32
            async with stack.client("bob") as client:
                assert (await client.post(f"/v1/runs/{run_id}/cancel")).status_code == 404
                assert (await client.get(f"/v1/runs/{run_id}/events")).status_code == 404

    asyncio.run(scenario())


def test_errors_have_stable_codes_and_retry_advice(dsn: Dsn) -> None:
    """错误码与状态码对应；上游给出的等待时间写入 Retry-After；参数错误指出字段。"""
    busy = AgentWeftError(
        ErrorCode.UPSTREAM_THROTTLED, "繁忙", phase=Phase.UPSTREAM, retryable=True, retry_after_s=7
    )

    async def scenario() -> None:
        """依次触发几类错误。"""
        notices = Notices(busy)
        async with notices.stack(dsn) as stack, stack.client("alice") as client:
            invoke = "/v1/apps/notice-ask/invoke"
            _strict(stack)
            throttled = await client.post(invoke, json=_question())
            assert throttled.status_code == 503
            assert throttled.headers["Retry-After"] == "7"
            error = throttled.json()["error"]
            assert (error["code"], error["retryable"]) == ("upstream_throttled", True)
            assert error["trace_id"] == throttled.headers["X-Trace-Id"]
            for path, body, status, code in (
                (invoke, _question(""), 422, "invalid_input"),
                (invoke, {}, 422, "invalid_input"),
                ("/v1/apps/none/invoke", {"input": {}}, 404, "not_found"),
                ("/v1/apps/notice-publishing/invoke", {"input": {"text": "x"}}, 422, "unsupported"),
            ):
                reply = await client.post(path, json=body)
                assert (reply.status_code, reply.json()["error"]["code"]) == (status, code), path
            described = (await client.get("/v1/apps/notice-ask")).json()
            assert (described["mode"], described["needs_session"]) == ("inline", True)
            assert "text" in described["input_schema"]["properties"]
            notices.users.grants["alice"].clear()
            assert (await client.get("/v1/apps/notice-ask")).status_code == 403

    asyncio.run(scenario())


async def _events(response: httpx2.Response) -> AsyncIterator[tuple[str, int, dict[str, Any]]]:
    """解析事件流。

    Args:
        response: 流式响应。

    Yields:
        事件类型、序号与内容。
    """
    async for event in EventSource(cast(Any, response)).aiter_sse():
        if not event.data:
            continue  # 心跳
        yield event.event, int(event.id or 0), event.json()


def test_events_resume_without_gaps_and_stop_after_revocation(dsn: Dsn, short: Path) -> None:
    """断线后按序号续读，不缺不重；撤销权限后订阅很快结束，且不影响停机。"""

    async def scenario() -> None:
        """反复读一个事件后断开，再续读到最后，然后撤权。"""
        notices = Notices()
        async with (
            notices.stack(dsn) as stack,
            listening(stack, short / "api"),
            connect(short / "api", "alice") as client,
        ):
            _strict(stack)
            run_id, _ = await publish(notices, stack)
            path = f"/v1/runs/{run_id}/events"
            async with client.stream("GET", path) as response:
                first = await anext(_events(response))
            assert first[:2] == ("run.accepted", 1)
            for index in range(_RECONNECTS):
                seen = str(index % 3)
                async with client.stream("GET", path, headers={"Last-Event-ID": seen}) as response:
                    assert (await anext(_events(response)))[1] == int(seen) + 1
            numbers = []
            async with client.stream("GET", path, headers={"Last-Event-ID": "1"}) as response:
                async for kind, number, _ in _events(response):
                    numbers.append(number)
                    if kind == "run.waiting":
                        notices.users.grants["alice"].clear()
            assert numbers == list(range(2, 2 + len(numbers)))

    asyncio.run(asyncio.wait_for(scenario(), 30))


class _Endless:
    """一直输出文字、直到被中止的模型。

    Attributes:
        stopped: 是否已经释放连接。
    """

    def __init__(self) -> None:
        """准备记录。"""
        self.stopped = asyncio.Event()

    async def complete(self, request: ModelRequest) -> ModelReply:
        """不使用。

        Args:
            request: 请求。

        Returns:
            空回复。
        """
        return ModelReply()

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelReply]:
        """一直输出。

        Args:
            request: 请求。

        Yields:
            文字片段。
        """
        try:
            while True:
                yield ModelReply("字")
                await asyncio.sleep(0.01)
        finally:
            self.stopped.set()


def test_disconnecting_a_stream_stops_the_work(dsn: Dsn, short: Path) -> None:
    """客户端断开流式请求后，业务代码与模型调用随即中止。"""

    async def scenario() -> None:
        """读几个事件后断开。"""
        notices, endless = Notices(), _Endless()
        notices.model.stream = endless.stream  # type: ignore[assignment, method-assign]
        async with (
            notices.stack(dsn) as stack,
            listening(stack, short / "api"),
            connect(short / "api", "alice") as client,
        ):
            body = _question()
            async with client.stream("POST", "/v1/apps/notice-ask/stream", json=body) as response:
                assert (await anext(_events(response)))[0] == "text.delta"
            await asyncio.wait_for(endless.stopped.wait(), 5)

    asyncio.run(asyncio.wait_for(scenario(), 30))


def test_stream_ends_with_the_result_or_the_error(dsn: Dsn) -> None:
    """流式短请求先返回文字，最后一条是结果或错误，内容与非流式一致。"""

    async def scenario() -> None:
        """一次成功，一次失败。"""
        notices = Notices("好的", AgentWeftError(ErrorCode.INTERNAL, "x", phase=Phase.RESULT))
        async with notices.stack(dsn) as stack, stack.client("alice") as client:
            body = _question()
            for expected in ("run.succeeded", "run.failed"):
                async with client.stream(
                    "POST", "/v1/apps/notice-ask/stream", json=body
                ) as response:
                    received = [(kind, data) async for kind, _, data in _events(response)]
                assert received[-1][0] == expected
                if expected == "run.succeeded":
                    assert "".join(data["text"] for _, data in received[:-1]) == "好的"
                    assert received[-1][1]["output"]["text"] == "好的"
                    assert received[-1][1]["usage"]["output_tokens"] == 5
                else:
                    assert received[-1][1]["error"]["code"] == "internal"

    asyncio.run(scenario())


def test_tool_gateway_follows_the_same_rules(dsn: Dsn) -> None:
    """外部系统只能使用应用声明过的工具与写动作；重复提案返回同一个动作。"""

    async def scenario() -> None:
        """调用工具与提交写动作。"""
        notices = Notices()
        async with notices.stack(dsn) as stack, stack.client("alice") as client:
            _strict(stack)
            base = "/v1/apps/notice-publishing"
            tools = "/v1/apps/notice-ask/tools"
            found = await client.post(f"{tools}/articles.search.v1/call", json={"input": {}})
            assert found.json()["output"]["items"]
            missing = await client.post(f"{tools}/none/call", json={"input": {}})
            assert missing.status_code == 404
            notice = {"title": "演练", "body": "周五"}
            proposal = {"action": "notice.publish.v1", "input": notice}
            first = (await client.post(f"{base}/actions", json=proposal)).json()
            again = (await client.post(f"{base}/actions", json=proposal)).json()
            assert (first["created"], again["created"]) == (True, False)
            assert first["action_id"] == again["action_id"]
            other = {"action": "notice.publish.v1", "input": {**notice, "body": "周六"}}
            assert (await client.post(f"{base}/actions", json=other)).status_code == 409
            assert (
                await client.post(f"{base}/actions", json={"action": "none", "input": {}})
            ).status_code == 404
            notices.users.grants["alice"].discard("articles.read")
            denied = await client.post(f"{tools}/articles.search.v1/call", json={"input": {}})
            assert denied.status_code == 403

    asyncio.run(scenario())


def test_feedback_is_linked_to_the_trace(dsn: Dsn) -> None:
    """反馈按链路编号保存；编号格式不对时拒绝。"""

    async def scenario() -> None:
        """提交两次反馈。"""
        notices = Notices("好的")
        async with notices.stack(dsn) as stack, stack.client("alice") as client:
            reply = await client.post("/v1/apps/notice-ask/invoke", json=_question())
            path = "/v1/apps/notice-ask/feedback"
            body = {"trace_id": reply.headers["X-Trace-Id"], "rating": -1, "reason": "不准确"}
            assert (await client.post(path, json=body)).status_code == 204
            assert (await client.post(path, json={**body, "trace_id": "x"})).status_code == 422

    asyncio.run(scenario())


def test_readiness_depends_on_the_database(short: Path) -> None:
    """数据库不可用时未就绪，但进程仍然存活。"""

    async def scenario() -> None:
        """不连接数据库，直接访问检查接口。"""
        app = create_app(Notices().platform, f"host={short} dbname=none")
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://x") as client:
            assert (await client.get("/healthz")).status_code == 200
            assert (await client.get("/readyz")).status_code == 503

    asyncio.run(scenario())


# 只含文字的数据，下面的几个应用共用。
class Text(BaseModel):
    # 内容。
    text: str = ""


async def _write(run: Run, data: Text) -> Text:
    """返回 Skill 的正文；分两次加载，用来确认版本固定。

    Args:
        run: 运行接口。
        data: Skill 引用。

    Returns:
        两次加载到的引用与正文。
    """
    first, second = await run.skill(data.text), await run.skill(data.text)
    assert first == second
    return Text(text=f"{first.ref} {first.document}")


@dataclass(frozen=True)
class Note:
    """流程状态中的嵌套对象，恢复后应当仍是同一类型。

    Attributes:
        text: 内容。
    """

    text: str


class Sleep(TypedDict, total=False):
    """不使用 pydantic 的流程状态，第三方库创建的图多为这种形式。

    Attributes:
        note: 等待之前写入的内容。
        text: 等待之后根据 `note` 得出的结果。
    """

    note: Note
    text: str


async def _sleep(run: Run, data: Text) -> Text:
    """等待到指定时刻。

    Args:
        run: 运行接口。
        data: 输入，原样返回。

    Returns:
        输入。
    """

    def prepare(state: Sleep) -> Sleep:
        """写入嵌套对象。"""
        return {"note": Note(data.text)}

    def rest(state: Sleep, runtime: Runtime[FlowContext]) -> Sleep:
        """等待 0.3 秒。节点重跑时重新计算的时刻不起作用。"""
        wait_until(runtime.context.run, datetime.now(UTC) + timedelta(seconds=0.3))
        return {"text": f"{state['note'].text}醒了"}

    graph = StateGraph(Sleep, FlowContext)
    graph.add_node("prepare", prepare)
    graph.add_node("rest", rest)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "rest")
    graph.add_edge("rest", END)
    compiled = graph.compile(checkpointer=checkpoints(run))
    final = await run_graph(run, compiled, {}, max_steps=10)
    return Text(text=final["text"])


async def _launch(run: Run, data: Text) -> Text:
    """启动长任务并跟随到结束。

    Args:
        run: 运行接口。
        data: 请求键，相同的键得到同一个任务。

    Returns:
        是否新建，以及收到的事件类型。
    """
    ticket = await run.start(SLEEPER, Text(text="睡"), data.text)
    kinds = [event.kind async for event in run.follow(ticket, 10)]
    return Text(text=f"{ticket.created} {' '.join(kinds)}")


def _application(name: str, handler: Any, mode: Mode, **options: Any) -> Application[Text, Text]:
    """声明一个测试应用。

    Args:
        name: 名称。
        handler: 业务入口。
        mode: 执行方式。
        options: 其他声明。

    Returns:
        应用声明。
    """
    return Application(
        name=name,
        permission="demo",
        input=Text,
        output=Text,
        handler=handler,
        mode=mode,
        budget=Budget(wall_s=20, tool_calls=1),
        **options,
    )


# 等待一段时间的长任务。
SLEEPER = _application("demo.sleeper", _sleep, Mode.DURABLE)
# 启动并跟随长任务的短请求。
LAUNCHER = _application("demo.launcher", _launch, Mode.INLINE, starts=frozenset({"demo.sleeper"}))
# 使用个人 Skill 的短请求。
WRITER = _application("demo.writer", _write, Mode.INLINE, skills=True)


def _demo(dsn: Dsn) -> AbstractAsyncContextManager[Stack]:
    """启动包含上述应用的环境。

    Args:
        dsn: 由角色得出连接串。

    Returns:
        框架进程的上下文管理器。
    """
    catalog = Catalog("1.0.0")
    for application in (SLEEPER, LAUNCHER, WRITER):
        catalog.add(application)
    users = Users({"alice": {"demo"}, "bob": {"demo"}})
    entries = [
        InstanceEntry(tenant="local", id="sleeper", application="demo.sleeper"),
        InstanceEntry(
            tenant="local",
            id="launcher",
            application="demo.launcher",
            config={"starts": {"demo.sleeper": "sleeper"}},
        ),
        InstanceEntry(tenant="local", id="writer", application="demo.writer"),
    ]
    platform = Platform(catalog=catalog, identity=users, access=users)
    return Stack.running(platform, entries, dsn)


def test_short_request_starts_and_follows_a_waiting_run(dsn: Dsn) -> None:
    """短请求启动长任务并跟随其事件；长任务按时唤醒；相同的键不重复启动。"""

    async def scenario() -> None:
        """启动两次。"""
        async with _demo(dsn) as stack, stack.client("alice") as client:
            for created in ("True", "False"):
                reply = await client.post(
                    "/v1/apps/launcher/invoke", json={"input": {"text": "demo-key-1"}}
                )
                first, *kinds = reply.json()["output"]["text"].split()
                assert first == created
                assert "run.waiting" in kinds
                assert kinds[-1] == "run.succeeded"

    asyncio.run(scenario())


def test_skills_are_private_versioned_and_optimistic(dsn: Dsn) -> None:
    """保存后需要启用；并发修改会冲突；他人看不到；停用后不能加载；可以指定旧版本。"""

    async def scenario() -> None:
        """依次保存、启用、升级与停用。"""
        async with _demo(dsn) as stack, stack.client("alice") as alice, stack.client("bob") as bob:
            path = "/v1/apps/writer/skills"

            async def use(client: httpx2.AsyncClient, ref: str = "brief") -> httpx2.Response:
                """在应用中加载 Skill。"""
                body = {"input": {"text": ref}}
                reply: httpx2.Response = await client.post("/v1/apps/writer/invoke", json=body)
                return reply

            async def save(document: str, generation: int) -> httpx2.Response:
                """保存一个版本。"""
                body = {"document": document, "generation": generation}
                return await alice.put(f"{path}/brief", json=body)

            async def activate(revision: int | None, generation: int) -> httpx2.Response:
                """启用或停用。"""
                body = {"revision": revision, "generation": generation}
                return await alice.post(f"{path}/brief/activation", json=body)

            assert (await save("第一版", 0)).json() == {"revision": 1}
            assert (await save("并发", 0)).status_code == 409
            assert (await use(alice)).status_code == 404
            [entry] = (await alice.get(path)).json()
            assert (await activate(1, entry["generation"])).status_code == 200
            assert (await use(alice)).json()["output"]["text"] == "brief@1 第一版"
            assert (await use(bob)).status_code == 404
            assert (await bob.get(path)).json() == []
            [entry] = (await alice.get(path)).json()
            assert (await save("第二版", entry["generation"])).json() == {"revision": 2}
            [entry] = (await alice.get(path)).json()
            assert entry["active_revision"] == 1
            await activate(2, entry["generation"])
            assert (await use(alice)).json()["output"]["text"] == "brief@2 第二版"
            assert (await use(alice, "brief@1")).json()["output"]["text"] == "brief@1 第一版"
            [entry] = (await alice.get(path)).json()
            await activate(None, entry["generation"])
            assert (await use(alice)).status_code == 404
            assert (await alice.get("/v1/apps/launcher/skills")).status_code == 404

    asyncio.run(scenario())
