"""测量短请求相对手写代码的额外耗时。用法: python -m docs.evidence.passthrough_overhead

三个独立进程各监听一个 Unix 套接字：返回固定内容的下游、手写的 FastAPI 透传、AgentWeft 透传。
同一个客户端逐个发送请求，两种实现交替测量，每轮得出各自的 P50、P95、P99，
再计算“每轮差值”的单侧 95% 上界。验收目标第 2 节要求三个上界都不超过 1 ms。
AgentWeft 进程同时编码全部链路数据，与线上开启监控时相同，只是编码后不经过网络发送。
另外核对：下游收到的请求与返回内容两边一致；停掉数据库后短请求仍然成功。
"""

import asyncio
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx2
import uvicorn
from fastapi import FastAPI, Request
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from pydantic import BaseModel, ConfigDict

from agentweft.adapters.http import HttpTool
from agentweft.adapters.observability import configure_export
from agentweft.contracts import Application, Budget, Mode, OutputPolicy, Run, Tool
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.publication import InstanceEntry, publish
from agentweft.kernel.services import Platform
from agentweft.server.app import create_app
from agentweft.storage.control import ControlStore
from agentweft.storage.database import Database
from agentweft.testing.users import Users
from agentweft.testing.postgres import LocalPostgres

ROUNDS, REQUESTS, WARMUP = 16, 400, 300
# 自由度 15 的 t 分布单侧 95% 分位数。
T_95 = 1.753
# 与检索问答相近的响应：8 段引用，约 6 KB。
CONTENT = {
    "code": 0,
    "answer": "示例回答。" * 40,
    "references": [{"id": f"R{i}", "score": 0.5, "text": "引用内容" * 60} for i in range(8)],
}


class Query(BaseModel):
    """问题。"""

    question: str
    top_k: int = 5


class Reply(BaseModel):
    """透传结果，保留下游的全部字段。"""

    model_config = ConfigDict(extra="allow")
    code: int


SEARCH = Tool(
    name="probe.search.v1",
    permission="probe.use",
    input=Query,
    output=Reply,
    timeout_s=10,
    output_policy=OutputPolicy.PASSTHROUGH,
)


async def relay(run: Run, query: Query) -> Reply:
    """原样转发。"""
    return await run.call(SEARCH, query)


RELAY = Application(
    name="probe.relay",
    permission="probe.use",
    input=Query,
    output=Reply,
    handler=relay,
    mode=Mode.INLINE,
    budget=Budget(wall_s=30, tool_calls=1),
    tools=(SEARCH,),
)


class Encoded(SpanExporter):
    """完成与线上相同的编码，然后丢弃。"""

    def export(self, spans) -> SpanExportResult:
        """编码一批片段。"""
        encode_spans(spans).SerializeToString()
        return SpanExportResult.SUCCESS


def client(socket: str) -> httpx2.AsyncClient:
    """访问一个 Unix 套接字。"""
    transport = httpx2.AsyncHTTPTransport(uds=socket)
    return httpx2.AsyncClient(transport=transport, base_url="http://probe", timeout=10)


def downstream() -> FastAPI:
    """返回固定内容，并记录收到的请求。"""
    app, seen = FastAPI(), []

    @app.post("/search")
    async def search(request: Request) -> dict:
        seen.append((request.method, str(request.url.path), (await request.body()).decode()))
        return CONTENT

    @app.get("/seen")
    async def recorded() -> dict:
        return {"count": len(seen), "distinct": sorted(set(seen))}

    return app


def handwritten(socket: str) -> FastAPI:
    """业务团队自己写的最小透传：校验输入、调用下游、返回 JSON。"""
    app, backend = FastAPI(), client(socket)

    @app.post("/v1/apps/relay/invoke")
    async def ask(body: dict[str, Query]) -> dict:
        response = await backend.post("/search", json=body["input"].model_dump())
        response.raise_for_status()
        return {"output": response.json()}

    return app


def platform(socket: str) -> Platform:
    """AgentWeft 的装配。"""
    catalog, users = Catalog("1.0.0"), Users({"alice": {"probe.use"}})
    catalog.add(RELAY)
    catalog.tool(SEARCH, HttpTool(client(socket), "/search"))
    return Platform(catalog=catalog, identity=users, access=users)


def serve(role: str, sockets: str) -> None:
    """运行一个服务进程。"""
    replay = f"{sockets}/replay"
    if role == "replay":
        app = downstream()
    elif role == "plain":
        app = handwritten(replay)
    else:
        configure_export("probe", "1.0.0", spans=Encoded())
        app = create_app(platform(replay), os.environ["AGENTWEFT_DSN"])
    uvicorn.run(app, uds=f"{sockets}/{role}", log_level="warning", access_log=False)


async def ask(target: httpx2.AsyncClient) -> tuple[float, dict]:
    """发送一次请求，返回毫秒数与响应。"""
    body = {"input": {"question": "示例问题", "top_k": 5}}
    start = time.perf_counter()
    response = await target.post("/v1/apps/relay/invoke", json=body)
    elapsed = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    return elapsed, response.json()


async def percentiles(target: httpx2.AsyncClient) -> list[float]:
    """一轮测量的 P50、P95、P99。"""
    cuts = st.quantiles([(await ask(target))[0] for _ in range(REQUESTS)], n=100)
    return [cuts[49], cuts[94], cuts[98]]


async def measure(sockets: str, server: LocalPostgres) -> None:
    """交替测量两种实现并输出结论。"""
    plain, weft, replay = (client(f"{sockets}/{role}") for role in ("plain", "weft", "replay"))
    weft.headers["Authorization"] = "Bearer alice"
    outputs = [(await ask(target))[1]["output"] for target in (plain, weft) for _ in range(WARMUP)]
    assert all(item == CONTENT for item in outputs), "返回内容不一致"
    samples = {id(plain): [], id(weft): []}
    for index in range(ROUNDS):
        for target in (plain, weft) if index % 2 == 0 else (weft, plain):
            samples[id(target)].append(await percentiles(target))
    for position, name in enumerate(("P50", "P95", "P99")):
        base = [row[position] for row in samples[id(plain)]]
        gaps = [b[position] - a[position] for a, b in zip(samples[id(plain)], samples[id(weft)])]
        upper = st.mean(gaps) + T_95 * st.stdev(gaps) / ROUNDS**0.5
        print(f"{name}  手写 {st.mean(base):.2f} ms  额外 {st.mean(gaps):+.2f} ms  上界 {upper:+.2f} ms")
    seen = (await replay.get("/seen")).json()
    expected = 2 * (WARMUP + ROUNDS * REQUESTS)
    print(f"下游请求 {seen['count']} 次，应为 {expected} 次；不同内容 {len(seen['distinct'])} 种")
    server.stop()
    print("数据库停止后:", json.dumps((await ask(weft))[1]["output"]["code"]), "（0 为成功）")


async def prepare(server: LocalPostgres, sockets: str) -> None:
    """登记应用实例。"""
    database = Database(server.dsn("dev_admin"), max_connections=1)
    await database.open()
    entry = InstanceEntry(tenant="local", id="relay", application="probe.relay")
    await publish(platform(sockets).catalog, ControlStore(database), [entry])
    await database.close()


def main() -> None:
    """启动全部进程，测量后停止。"""
    root = Path(tempfile.mkdtemp(prefix="aw-pass-", dir="/tmp"))
    server, processes = LocalPostgres(root / "pg"), []
    try:
        server.start()
        server.migrate()
        asyncio.run(prepare(server, str(root)))
        env = {**os.environ, "AGENTWEFT_DSN": server.dsn("dev_api")}
        for role in ("replay", "plain", "weft"):
            command = [sys.executable, "-m", "docs.evidence.passthrough_overhead", role, str(root)]
            processes.append(subprocess.Popen(command, env=env))
        deadline = time.monotonic() + 20
        while not all((root / role).exists() for role in ("replay", "plain", "weft")):
            assert time.monotonic() < deadline, "进程没有就绪"
            time.sleep(0.1)
        asyncio.run(measure(str(root), server))
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait()
        server.stop()
        shutil.rmtree(root)


if __name__ == "__main__":
    serve(*sys.argv[1:]) if len(sys.argv) > 1 else main()
