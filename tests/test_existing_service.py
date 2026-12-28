"""接入已有的同步服务：启动时装载数据、旧接口照常可用、线程中的阶段可观测，评测直接复用。"""

import asyncio
import contextvars
import threading
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi import APIRouter, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel

from agentweft.contracts import AgentWeftError, Budget, EventKind, Mode, Run
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.inline import invoke
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.services import Platform
from agentweft.server.apps import InvokeBody, stream_events
from agentweft.server.backend import CurrentBackend, CurrentUser
from agentweft.server.protocol import STATUS
from agentweft.testing import Stack, Users
from agentweft_eval import (
    Arm,
    Case,
    Criterion,
    HttpTarget,
    Metric,
    OpenEvalsGrader,
    Suite,
    Usage,
    ndcg,
)
from tests.evaluation import evaluate
from tests.small import Dsn, Text, application
from tests.telemetry import Observed


# 旧服务的回答。
class Found(BaseModel):
    # 按相关程度排列的文档编号。
    ids: list[str]


class Library:
    """已有的同步检索服务，自带线程池与内存索引。

    Attributes:
        index: 内存索引；没有装载时为空。
        opened: 装载次数。
        closed: 释放次数。
        blocked: 设置之前，关键词为“慢”的检索不会返回。
    """

    def __init__(self) -> None:
        """创建没有装载的服务。"""
        self.index: dict[str, str] = {}
        self.opened = self.closed = 0
        self.blocked = threading.Event()

    @asynccontextmanager
    async def loaded(self) -> AsyncIterator[None]:
        """装载索引，退出时释放。

        Yields:
            可以检索的期间。
        """
        self.opened += 1
        self.index = {f"d{number}": f"第 {number} 条" for number in range(30)}
        try:
            yield
        finally:
            self.closed += 1

    def search(self, run: Run, text: str) -> list[str]:
        """两个通道并行检索后合并。

        Args:
            run: 运行接口，只用来标记阶段。
            text: 文档序号，或“慢”。

        Returns:
            文档编号。
        """
        if text == "慢":
            self.blocked.wait(10)

        def channel(name: str) -> list[str]:
            """检索一个通道。"""
            with run.step(name) as step:
                found = [key for key in self.index if key == f"d{text}"]
                step.note(hits=len(found))
                return found

        with run.step("search"), ThreadPoolExecutor(2) as pool:
            jobs = [
                pool.submit(contextvars.copy_context().run, channel, name)
                for name in ("keyword", "vector")
            ]
            return list(dict.fromkeys(key for job in jobs for key in job.result()))


class OldRoute(APIRoute):
    """请求格式不正确时，返回旧接口自己的格式，而不是框架的格式。"""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """包装 FastAPI 的处理函数。

        Returns:
            处理函数。
        """
        handle = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            """转换校验错误。"""
            try:
                return await handle(request)
            except RequestValidationError:
                return JSONResponse({"code": 2}, 422)

        return guarded


# 旧接口的请求体。
class Asked(BaseModel):
    # 问题。
    q: str


def hosted(library: Library, wall_s: float = 5.0) -> Platform:
    """装配：应用、启动时装载的数据，以及保持原格式的旧接口。

    Args:
        library: 已有的服务。
        wall_s: 总时限，单位秒。

    Returns:
        平台装配。
    """

    async def answer(run: Run, question: Text) -> Found:
        """在线程中执行同步代码。"""
        found = Found(ids=await asyncio.to_thread(library.search, run, question.text))
        for item in found.ids:
            await run.publish(EventKind.TEXT_DELTA, {"text": item})
        return found

    old = APIRouter(route_class=OldRoute)

    @old.post("/search")
    async def search(body: Asked, backend: CurrentBackend, user: CurrentUser) -> Any:
        """旧接口：请求与返回的格式都不变。"""
        try:
            reply = await invoke(backend.services, user, "library", {"text": body.q})
        except AgentWeftError as error:
            return JSONResponse({"code": 1}, STATUS.get(error.code, 500))
        return {"code": 0, "data": reply.output}

    @old.post("/chat")
    async def chat(body: Asked, backend: CurrentBackend, user: CurrentUser) -> Any:
        """旧的流式接口：事件名称与字段都由旧前端决定。"""

        async def lines() -> AsyncIterator[str]:
            """逐条转换成旧格式。"""
            asked = InvokeBody(input={"text": body.q})
            async with aclosing(stream_events(backend, user, "library", asked)) as events:
                async for kind, payload in events:
                    match kind:
                        case EventKind.TEXT_DELTA:
                            yield f"data: message {payload['text']}\n\n"
                        case EventKind.SUCCEEDED:
                            yield "data: message_end\n\n"
                        case EventKind.FAILED:
                            error: Any = payload["error"]
                            yield f"data: error {error['code']}\n\n"

        return StreamingResponse(lines(), media_type="text/event-stream")

    @old.get("/v1/approvals")
    @old.get("/healthz")
    async def hijacked() -> str:
        """与框架接口重名，不应生效。"""
        return "hijacked"

    catalog, users = Catalog("1.0.0"), Users({"alice": {"demo"}})
    limits = {"budget": Budget(wall_s=wall_s, tool_calls=0), "output": Found}
    catalog.add(application("library", answer, Mode.INLINE, **limits))
    return Platform(
        catalog=catalog, identity=users, access=users, resources=library.loaded, routers=(old,)
    )


# 旧服务的应用实例。
ENTRIES = [InstanceEntry(tenant="local", id="library", application="library")]


def test_old_interface_keeps_working_on_the_framework(dsn: Dsn, observed: Observed) -> None:
    """旧接口格式不变，同时有了身份检查、链路编号与阶段；数据在接受请求前装载，退出时释放。"""
    library = Library()

    async def scenario() -> str:
        """经旧接口提问。"""
        async with Stack.running(hosted(library), ENTRIES, dsn) as stack:
            # 接口、Worker 与执行器各装载一次。
            assert (library.opened, library.closed) == (3, 0)
            async with stack.client("alice") as client:
                reply = await client.post("/search", json={"q": "7"})
                assert reply.json() == {"code": 0, "data": {"ids": ["d7"]}}
                refused = await client.post("/search", json={})
                assert (refused.status_code, refused.json()) == (422, {"code": 2})
                assert (await client.get("/v1/approvals")).json() == []
                assert (await client.get("/healthz")).json() == {"status": "ok"}
            async with stack.client("stranger") as client:
                assert (await client.post("/search", json={"q": "7"})).status_code == 401
            return reply.headers["X-Trace-Id"]

    number = asyncio.run(scenario())
    assert library.closed == 3
    names = [span.name for span in observed.spans(number)]
    assert names[:3] == ["request POST", "invoke library", "node search"]
    assert sorted(names[3:]) == ["node keyword", "node vector"]


def test_old_streaming_format_is_kept(dsn: Dsn) -> None:
    """旧前端依赖的流式格式由附加路由转换，执行、超时与错误处理仍由框架负责。"""
    library = Library()

    async def scenario() -> list[str]:
        """一次成功，一次超时。"""
        async with (
            Stack.running(hosted(library, wall_s=0.5), ENTRIES, dsn) as stack,
            stack.client("alice") as client,
        ):
            replies = [await client.post("/chat", json={"q": text}) for text in ("7", "慢")]
            library.blocked.set()
            return [reply.text for reply in replies]

    assert asyncio.run(scenario()) == [
        "data: message d7\n\ndata: message_end\n\n",
        "data: error deadline_exceeded\n\n",
    ]


def test_requests_time_out_even_if_a_thread_is_stuck(dsn: Dsn) -> None:
    """同步代码卡住时请求仍按时限结束，旧接口得到 504，其他请求不受影响。"""
    library = Library()

    async def scenario() -> None:
        """一个请求卡住，另一个照常完成。"""
        async with (
            Stack.running(hosted(library, wall_s=0.5), ENTRIES, dsn) as stack,
            stack.client("alice") as client,
        ):
            slow, quick = await asyncio.gather(
                client.post("/search", json={"q": "慢"}), client.post("/search", json={"q": "7"})
            )
            assert (slow.status_code, slow.json()) == (504, {"code": 1})
            assert quick.json()["data"] == {"ids": ["d7"]}
            library.blocked.set()

    asyncio.run(scenario())


def test_a_failed_load_stops_the_process(dsn: Dsn) -> None:
    """数据装载失败时进程直接退出，不会带着空数据提供服务。"""

    @asynccontextmanager
    async def broken() -> AsyncIterator[None]:
        """装载失败。"""
        raise OSError("索引文件损坏")
        yield

    library = Library()
    library.loaded = broken  # type: ignore[method-assign]

    async def scenario() -> None:
        """启动。"""
        async with Stack.running(hosted(library), ENTRIES, dsn):
            pass

    with pytest.raises(OSError, match="索引文件损坏"):
        asyncio.run(scenario())


def test_old_interface_is_evaluated_without_changes(dsn: Dsn, tmp_path: Path) -> None:
    """评测直接调用旧接口，新旧版本用同一份题目比较，每个回答都能找到链路。"""
    lines = [
        f'{{"item_id":"q{n:03d}","input":{{"text":"{n}"}},"expected":{{"output":{{"ids":["d{n}"]}}}}}}\n'
        for n in range(24)
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(lines), "utf-8")

    async def scenario() -> None:
        """用同一个服务充当新旧两个版本。"""
        async with (
            Stack.running(hosted(Library()), ENTRIES, dsn) as stack,
            stack.client("alice") as client,
        ):
            target = HttpTarget(
                client,
                "/search",
                lambda data: {"q": data["text"]} if isinstance(data, dict) else None,
                lambda body: (body["data"], Usage()),
            )
            answered = await target.ask(Case(item_id="q", input={"text": "1"}), "k")
            assert answered.trace_id and len(answered.trace_id) == 32
            suite = Suite(
                name="library",
                dataset=path,
                dataset_version="1",
                candidate=Arm(arm_id="new", system="library", version="2", target=target),
                baseline=Arm(arm_id="old", system="library", version="1", target=target),
                graders=(OpenEvalsGrader("ranking", "1", ndcg("ids", at=5)),),
                criteria=(
                    Criterion(
                        name="ranking",
                        metric=Metric.SCORE,
                        grader_id="ranking",
                        score_name="score",
                        margin=0.5,
                    ),
                ),
            )
            report = await evaluate(suite, tmp_path / "evidence")
            assert report.verdict.decision == "pass", report.verdict

    asyncio.run(scenario())
