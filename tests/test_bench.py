"""短请求：工具、模型、会话、权限与预算。不需要数据库。"""

import asyncio
import dataclasses
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import httpx2
import pytest
from pydantic import BaseModel

from agentweft.adapters.http import HttpTool
from agentweft.contracts import (
    AgentWeftError,
    Application,
    Budget,
    CallContext,
    ErrorCode,
    Mode,
    ModelReply,
    ModelRequest,
    Phase,
    Run,
    Tool,
)
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.errors import ConfigurationError
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.services import Platform
from agentweft.testing import Bench, ScriptedModel, Users
from examples.notices.contracts import WRITER, ArticleQuery, Articles, Notice
from tests.notices import Notices


async def rejected(call: Any) -> AgentWeftError:
    """执行一个应当失败的调用。

    Args:
        call: 协程。

    Returns:
        框架错误。
    """
    with pytest.raises(AgentWeftError) as caught:
        await call
    return caught.value


def test_answer_streams_text_and_remembers_the_session() -> None:
    """回答逐段返回；同一会话的后续提问带上之前的问题，其他会话看不到。"""

    async def scenario() -> None:
        """在同一会话中连续提问，再换一个会话。"""
        notices = Notices("八点开放", "不需要预约", "没有历史")
        bench, session = await notices.bench(), uuid4()
        first = await bench.invoke(
            "notice-ask",
            {"text": "几点开放", "keyword": "开放"},
            notices.principal(),
            session_id=session,
        )
        assert first.text == "八点开放"
        assert first.output.model_dump() == {"text": "八点开放", "sources": ["A1"]}
        await bench.invoke(
            "notice-ask", {"text": "要预约吗"}, notices.principal(), session_id=session
        )
        await bench.invoke("notice-ask", {"text": "你好"}, notices.principal(), session_id=uuid4())
        asked = [
            [message["content"] for message in request.messages if message["role"] == "user"]
            for request in notices.model.requests
        ]
        assert asked == [["几点开放"], ["几点开放", "要预约吗"], ["你好"]]

    asyncio.run(scenario())


def test_undeclared_fields_from_downstream_are_dropped() -> None:
    """下游多返回的字段不会进入业务代码与提示词。"""

    async def scenario() -> None:
        """模拟器会多返回 `internal_cost`。"""
        notices = Notices("好")
        raw = (await notices.downstream.get("/articles")).json()
        assert "internal_cost" in raw
        await (await notices.bench()).invoke(
            "notice-ask", {"text": "问"}, notices.principal(), session_id=uuid4()
        )
        assert "internal_cost" not in str(notices.model.requests[0].messages)

    asyncio.run(scenario())


def test_requests_without_permission_never_reach_downstream() -> None:
    """缺少应用权限或工具权限时直接拒绝，模型没有被调用。"""

    async def scenario() -> None:
        """依次去掉两种权限。"""
        notices = Notices()
        bench = await notices.bench()
        question = {"text": "问"}
        stranger = await rejected(
            bench.invoke("notice-ask", question, notices.principal("ops"), session_id=uuid4())
        )
        no_tool = await rejected(
            bench.invoke("notice-ask", question, notices.principal("bob"), session_id=uuid4())
        )
        assert stranger.code is no_tool.code is ErrorCode.FORBIDDEN
        assert notices.model.requests == []

    asyncio.run(scenario())


def test_invalid_input_is_reported_by_field_name() -> None:
    """输入不符合契约时指出字段，不回显内容。"""

    async def scenario() -> None:
        """提交空问题与多余的敏感内容。"""
        notices = Notices()
        error = await rejected(
            (await notices.bench()).invoke(
                "notice-ask", {"text": "", "keyword": 7}, notices.principal(), session_id=uuid4()
            )
        )
        assert error.code is ErrorCode.INVALID_INPUT
        assert "text" in str(error)

    asyncio.run(scenario())


def _single_tool_platform(
    handler: Any, budget: Budget, *, max_concurrency: int | None = None, replicas: int = 1
) -> tuple[Platform, list[InstanceEntry]]:
    """装配一个只调用一次工具的应用。

    Args:
        handler: 工具实现。
        budget: 应用预算。
        max_concurrency: 工具的并发上限。
        replicas: 进程数。

    Returns:
        平台与应用实例。
    """
    tool = Tool(
        name="probe.v1",
        permission="use",
        input=ArticleQuery,
        output=Articles,
        timeout_s=0.2,
        max_concurrency=max_concurrency,
    )

    async def call_once(run: Run, data: ArticleQuery) -> Articles:
        """调用一次工具。"""
        return await run.call(tool, data)

    catalog = Catalog("1")
    catalog.add(
        Application(
            name="probe",
            permission="use",
            input=ArticleQuery,
            output=Articles,
            handler=call_once,
            mode=Mode.INLINE,
            budget=budget,
            tools=(tool,),
        )
    )
    catalog.tool(tool, handler)
    users = Users({"u": {"use"}})
    platform = Platform(catalog=catalog, identity=users, access=users, replicas=replicas)
    return platform, [InstanceEntry(tenant="local", id="probe", application="probe")]


def test_identity_in_the_input_is_ignored() -> None:
    """输入中夹带的租户、用户与令牌不起作用，工具只看到登录身份。"""
    seen: list[tuple[Any, dict[str, Any]]] = []

    async def handler(ctx: CallContext, data: ArticleQuery) -> Any:
        """记录工具实际得到的身份与输入。"""
        seen.append((ctx.principal, data.model_dump()))
        return {"items": []}

    async def scenario() -> None:
        """在输入中冒充另一个用户。"""
        platform, entries = _single_tool_platform(handler, Budget(wall_s=5, tool_calls=1))
        forged = {"keyword": "k", "tenant_id": "other", "principal": "root", "token": "secret"}
        await (await Bench.create(platform, entries)).invoke(
            "probe", forged, Users({}).principal("u")
        )

    asyncio.run(scenario())
    assert seen == [(Users({}).principal("u"), {"keyword": "k"})]


@pytest.mark.parametrize(
    ("returned", "code"),
    [
        ({"items": [{"id": "1", "title": "t"}]}, ErrorCode.UPSTREAM_INVALID),
        ("不是对象", ErrorCode.UPSTREAM_INVALID),
        (KeyError("内部细节"), ErrorCode.INTERNAL),
        (
            AgentWeftError(
                ErrorCode.UPSTREAM_THROTTLED, "限流", phase=Phase.UPSTREAM, upstream_status=429
            ),
            ErrorCode.UPSTREAM_THROTTLED,
        ),
    ],
)
def test_tool_failures_keep_their_meaning(returned: Any, code: ErrorCode) -> None:
    """返回内容不符合契约、意外错误与上游错误各有自己的错误码，且不泄露内部细节。"""

    async def handler(_: CallContext, __: ArticleQuery) -> Any:
        """返回或抛出指定内容。"""
        if isinstance(returned, Exception):
            raise returned
        return returned

    async def scenario() -> None:
        """调用一次并核对错误。"""
        platform, entries = _single_tool_platform(handler, Budget(wall_s=5, tool_calls=1))
        bench = await Bench.create(platform, entries)
        error = await rejected(bench.invoke("probe", {}, Users({}).principal("u")))
        assert error.code is code
        assert "内部细节" not in str(error)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("wall_s", "code"),
    [(5.0, ErrorCode.UPSTREAM_TIMEOUT), (0.1, ErrorCode.DEADLINE_EXCEEDED)],
)
def test_single_call_timeout_differs_from_total_deadline(wall_s: float, code: ErrorCode) -> None:
    """单次调用超时与总时限已到使用不同的错误码。"""

    async def handler(_: CallContext, __: ArticleQuery) -> Any:
        """一直不返回。"""
        await asyncio.sleep(10)

    async def scenario() -> None:
        """工具时限 0.2 秒，分别配合更长和更短的总时限。"""
        platform, entries = _single_tool_platform(handler, Budget(wall_s=wall_s, tool_calls=1))
        bench = await Bench.create(platform, entries)
        assert (await rejected(bench.invoke("probe", {}, Users({}).principal("u")))).code is code

    asyncio.run(scenario())


def test_concurrency_never_exceeds_the_share_of_one_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """上限按进程数平分；超出的请求短暂等待后返回过载，不会无限排队。"""
    monkeypatch.setattr("agentweft.kernel.limits._QUEUE_WAIT_S", 0.05)
    running, peak = 0, 0

    async def handler(_: CallContext, __: ArticleQuery) -> Any:
        """记录同时执行的数量。"""
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.15)
        running -= 1
        return {"items": []}

    async def scenario() -> None:
        """两个进程共 4 个名额，本进程同时发出 10 个请求。"""
        platform, entries = _single_tool_platform(
            handler, Budget(wall_s=5, tool_calls=1), max_concurrency=4, replicas=2
        )
        bench = await Bench.create(platform, entries)
        user = Users({}).principal("u")
        results = await asyncio.gather(
            *(bench.invoke("probe", {}, user) for _ in range(10)), return_exceptions=True
        )
        codes = [item.code for item in results if isinstance(item, AgentWeftError)]
        assert peak == 2
        assert codes == [ErrorCode.OVERLOADED] * 8

    asyncio.run(scenario())


def test_two_models_of_one_service_share_its_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """并发上限属于模型服务，换用服务中的另一个模型不会得到额外名额。"""

    async def scenario() -> None:
        """占满一个模型的名额，再调用同一服务的另一个模型。"""
        notices = Notices(always="好")
        notices.platform.catalog.models["primary"] = dataclasses.replace(
            notices.platform.catalog.models["primary"], max_concurrency=1
        )
        other = notices.entries[0].model_copy(deep=True, update={"id": "notice-ask-2"})
        other.config["models"]["writer"]["model"] = "another"
        bench = await Bench.create(notices.platform, [notices.entries[0], other])
        blocked = asyncio.Event()

        async def slow(_: Any) -> Any:
            """占住名额直到测试放行。"""
            await blocked.wait()

        original = notices.model.complete
        monkeypatch.setattr(notices.model, "complete", slow)
        first = asyncio.create_task(
            bench.invoke("notice-ask", {"text": "一"}, notices.principal(), session_id=uuid4())
        )
        await asyncio.sleep(0.05)
        monkeypatch.setattr(notices.model, "complete", original)
        error = await rejected(
            bench.invoke("notice-ask-2", {"text": "二"}, notices.principal(), session_id=uuid4())
        )
        first.cancel()
        assert error.code is ErrorCode.OVERLOADED

    asyncio.run(scenario())


async def _write(run: Run, data: ArticleQuery) -> Notice:
    """生成一份公告。

    Args:
        run: 运行接口。
        data: 输入，不使用。

    Returns:
        公告。
    """
    return await run.generate(WRITER, [], Notice)


def _generating_platform(
    model: Any, tokens: int, handler: Any = _write, output: type[BaseModel] = Notice
) -> tuple[Platform, list[InstanceEntry]]:
    """装配一个只使用模型的应用。

    Args:
        model: 模型。
        tokens: 令牌预算。
        handler: 业务入口。
        output: 输出模型。

    Returns:
        平台与应用实例。
    """
    catalog = Catalog("1")
    catalog.add(
        Application(
            name="write",
            permission="use",
            input=ArticleQuery,
            output=output,
            handler=handler,
            mode=Mode.INLINE,
            budget=Budget(wall_s=30, tool_calls=1, model_tokens=tokens),
            models=(WRITER,),
        )
    )
    catalog.model("m", model)
    users = Users({"u": {"use"}})
    config = {"models": {"writer": {"client": "m", "model": "any"}}}
    return Platform(catalog=catalog, identity=users, access=users), [
        InstanceEntry(tenant="local", id="write", application="write", config=config)
    ]


def test_malformed_model_output_is_corrected_then_rejected() -> None:
    """输出不符合契约时把问题告诉模型并重试，三次仍不符合则报错。"""

    async def scenario() -> None:
        """先在第二次改正，再始终不改正。"""
        user = Users({}).principal("u")
        good = ScriptedModel('{"title": "缺正文"}', '```json\n{"title": "t", "body": "b"}\n```')
        platform, entries = _generating_platform(good, 1000)
        outcome = await (await Bench.create(platform, entries)).invoke("write", {}, user)
        assert outcome.output == Notice(title="t", body="b")
        assert "body" in str(good.requests[1].messages[-1]["content"])

        bad = ScriptedModel(always="不是 JSON")
        platform, entries = _generating_platform(bad, 1000)
        error = await rejected((await Bench.create(platform, entries)).invoke("write", {}, user))
        assert error.code is ErrorCode.UPSTREAM_INVALID
        assert len(bad.requests) == 3

    asyncio.run(scenario())


@pytest.mark.parametrize("streaming", [False, True])
def test_model_failure_keeps_its_original_cause(streaming: bool) -> None:
    """模型客户端已归一的错误原样抛出，原始原因仍可在排障时看到。"""
    refused = ConnectionError("连接被拒绝")

    class Broken:
        """连接失败，并按约定转换成框架错误的模型。"""

        async def complete(self, request: ModelRequest) -> ModelReply:
            """抛出带有原始原因的框架错误。"""
            raise AgentWeftError(
                ErrorCode.UPSTREAM_UNAVAILABLE, "连不上", phase=Phase.UPSTREAM
            ) from refused

        async def stream(self, request: ModelRequest) -> AsyncIterator[ModelReply]:
            """第一段就失败。"""
            yield await self.complete(request)

    async def ask(run: Run, data: ArticleQuery) -> Articles:
        """调用一次模型。"""
        if streaming:
            async for _ in run.stream(WRITER, []):
                pass
        await run.generate(WRITER, [], Notice)
        return Articles(items=[])

    async def scenario() -> None:
        """执行一次。"""
        platform, entries = _generating_platform(Broken(), 100, ask, Articles)
        call = (await Bench.create(platform, entries)).invoke("write", {}, Users({}).principal("u"))
        error = await rejected(call)
        assert (error.code, error.__cause__) == (ErrorCode.UPSTREAM_UNAVAILABLE, refused)

    asyncio.run(scenario())


def test_token_budget_stops_further_model_calls() -> None:
    """令牌用完后不再调用模型。"""

    async def scenario() -> None:
        """每次回复 15 个令牌，预算只够一次。"""
        model = ScriptedModel(always="不是 JSON")
        platform, entries = _generating_platform(model, 15)
        error = await rejected(
            (await Bench.create(platform, entries)).invoke("write", {}, Users({}).principal("u"))
        )
        assert error.code is ErrorCode.BUDGET_EXHAUSTED
        assert len(model.requests) == 1

    asyncio.run(scenario())


def test_limits_smaller_than_process_count_fail_at_startup() -> None:
    """并发上限分不到每个进程时，启动即失败并指出名称。"""
    with pytest.raises(ConfigurationError, match=r"probe\.v1"):
        _single_tool_platform(None, Budget(wall_s=1, tool_calls=1), max_concurrency=1, replicas=2)


@pytest.mark.parametrize(
    ("question", "code"), [("等待", ErrorCode.UPSTREAM_TIMEOUT), ("提前结束", None)]
)
def test_stalled_or_abandoned_stream_is_noticed(question: str, code: ErrorCode | None) -> None:
    """模型停住不动时按单次时限报错，不必等到总时限；没有得到用量的调用单独计数。"""

    class Stalling:
        """输出一段文字之后不再有任何输出的模型。"""

        async def stream(self, request: ModelRequest) -> AsyncIterator[ModelReply]:
            """输出一段后停住。"""
            yield ModelReply("开头")
            await asyncio.sleep(60)

    meters: list[Any] = []

    async def talk(run: Any, data: ArticleQuery) -> Articles:
        """读取模型输出，按输入决定是否提前结束。"""
        meters.append(run.caller.meter)
        async for _ in run.stream(WRITER, []):
            if data.keyword == "提前结束":
                break
        return Articles(items=[])

    async def scenario() -> None:
        """单次时限 0.2 秒，总时限 30 秒。"""
        platform, entries = _generating_platform(Stalling(), 100, talk, Articles)
        entries[0].config["models"]["writer"]["timeout_s"] = 0.2
        bench = await Bench.create(platform, entries)
        call = bench.invoke("write", {"keyword": question}, Users({}).principal("u"))
        async with asyncio.timeout(3):
            if code:
                assert (await rejected(call)).code is code
            else:
                await call
        assert meters[0].unreported_calls == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("failure", "attempts"), [(httpx2.RemoteProtocolError, 2), (httpx2.ConnectError, 1)]
)
def test_dropped_connection_is_retried_once(failure: type[httpx2.HTTPError], attempts: int) -> None:
    """复用的空闲连接恰好被下游关闭时，只读工具重试一次；连不上则直接报告，不重复等待。"""
    seen: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        """第一次失败，之后成功。"""
        seen.append(request)
        if len(seen) == 1:
            raise failure("断开")
        return httpx2.Response(200, json={"items": []})

    async def scenario() -> None:
        """调用一次工具。"""
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
        tool: Any = HttpTool(client, "http://downstream/search")
        platform, entries = _single_tool_platform(tool, Budget(wall_s=5, tool_calls=1))
        bench = await Bench.create(platform, entries)
        call = bench.invoke("probe", {}, Users({}).principal("u"))
        if attempts == 1:
            assert (await rejected(call)).code is ErrorCode.UPSTREAM_UNAVAILABLE
        else:
            await call
        assert len(seen) == attempts

    asyncio.run(scenario())
