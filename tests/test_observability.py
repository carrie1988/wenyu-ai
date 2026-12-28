"""可观测性：一次请求能从头查到尾，正文与凭据不外泄，观测后端故障不影响业务。"""

import asyncio
import base64
import dataclasses
import json
import logging
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from functools import partial
from typing import Any
from uuid import uuid4

import pytest
from opentelemetry import trace

from agentweft.__main__ import drain_s, update_health
from agentweft.adapters import observability
from agentweft.adapters.observability import HealthGauges, JsonFormatter
from agentweft.adapters.redaction import Redactor
from agentweft.contracts import AgentWeftError, Budget, Mode
from agentweft.kernel.logcontext import bind_log_context
from agentweft.kernel.telemetry import Telemetry
from agentweft.kernel.upkeep import background, repeat
from agentweft.storage.database import Database
from tests.notices import Notices, publish
from tests.telemetry import Observed

# 调用方传入的链路编号。
TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"


def test_one_trace_covers_waiting_approval_and_delivery(
    dsn: Callable[[str], str], observed: Observed
) -> None:
    """从接口、流程、模型、提案，到审批之后的写入与恢复执行，都在同一条链路上。"""

    async def scenario() -> str:
        """启动、审批并等待完成。"""
        notices = Notices()
        async with notices.stack(dsn) as stack:
            run_id, action_id = await publish(notices, stack)
            await stack.decide("bob", action_id)
            return str((await stack.wait("alice", run_id))["trace_id"])

    spans = observed.spans(asyncio.run(scenario()))
    names = [span.name for span in spans]
    for expected in (
        "run notice.publishing",
        "model sim-writer",
        "propose notice.publish.v1",
        "submit notice.publish.v1",
    ):
        assert expected in names
    # 等待审批前后各执行一次。
    outcomes = [
        (span.attributes or {})["agentweft.outcome"]
        for span in spans
        if span.name == "run notice.publishing"
    ]
    assert outcomes == ["waiting", "ok"]
    text = "".join(span.to_json() for span in spans)
    # 带有动作编号，可以从链路找到账本记录。
    assert "agentweft.action_id" in text
    for secret in ("消防演练", "周五下午三点"):
        assert secret not in text
        assert json.dumps(secret)[1:-1] not in text


def test_caller_trace_is_continued_to_downstream(
    dsn: Callable[[str], str], observed: Observed
) -> None:
    """调用方带来的链路继续使用，并传给下游；失败的响应同样带有链路编号。"""

    async def scenario() -> list[str]:
        """带着链路标识提问，再提交一个无效请求。"""
        notices = Notices("好")
        seen: list[str] = []

        async def note(request: Any) -> None:
            """记录下游收到的链路标识。"""
            seen.append(request.headers["traceparent"])

        notices.downstream.event_hooks["request"].append(note)
        headers = {"traceparent": f"00-{TRACE}-00f067aa0ba902b7-01"}
        async with notices.stack(dsn) as stack, stack.client("alice") as client:
            path, body = "/v1/apps/notice-ask/invoke", {"input": {"text": "几点"}}
            body["session_id"] = str(uuid4())  # type: ignore[assignment]
            reply = await client.post(path, json=body, headers=headers)
            assert (reply.status_code, reply.headers["x-trace-id"]) == (200, TRACE)
            failed = await client.post(path, json={"input": {}}, headers=headers)
            assert (failed.status_code, failed.headers["x-trace-id"]) == (422, TRACE)
        return seen

    seen = asyncio.run(scenario())
    assert [value.split("-")[1] for value in seen] == [TRACE]
    names = [span.name for span in observed.spans(TRACE)]
    assert "tool articles.search.v1" in names
    assert "invoke notice.ask" in names


def test_metrics_separate_outcomes_without_identifiers(observed: Observed) -> None:
    """耗时按操作与结果码区分，令牌按方向累计；标签中没有编号，取值数量有限。"""

    async def scenario() -> None:
        """一次成功，一次没有权限。"""
        notices = Notices("好")
        bench = await notices.bench()
        question = {"text": "问"}
        await bench.invoke("notice-ask", question, notices.principal(), session_id=uuid4())
        with pytest.raises(AgentWeftError):
            await bench.invoke("notice-ask", question, notices.principal("ops"))

    asyncio.run(scenario())
    labels = [label for label, _ in observed.points("agentweft.operation.duration")]
    invocations = {item["outcome"] for item in labels if item["name"] == "notice.ask"}
    assert {"ok", "forbidden"} <= invocations
    assert all(item.keys() == {"operation", "name", "outcome"} for item in labels)
    directions = {label["direction"] for label, _ in observed.points("agentweft.model.tokens")}
    assert directions == {"input", "output"}


def test_spans_are_sent_in_small_batches(observed: Observed) -> None:
    """一次只编码少量片段：编码期间其他线程不能运行，批量太大会让同时进行的请求明显变慢。"""
    telemetry = Telemetry()
    with telemetry.node("batch") as span:
        for _ in range(500):
            with telemetry.node("item"):
                pass
    number = trace.format_trace_id(span.get_span_context().trace_id)
    assert len(observed.spans(number)) == 501
    assert observed.largest_batch <= 32


def test_health_snapshot_is_exported(observed: Observed) -> None:
    """排队、转人工等数量作为指标导出，用于告警。"""
    gauges = HealthGauges()
    gauges.latest = {"actions_manual": 2.0}
    found = {label["name"]: point.value for label, point in observed.points("agentweft.health")}
    assert found["actions_manual"] == 2.0


def test_health_watch_survives_a_database_outage() -> None:
    """数据库不可用时清空指标并继续采集，不会从此停在旧值上。"""

    async def scenario() -> None:
        """在连不上数据库的情况下采集几个周期。"""
        gauges = HealthGauges()
        # 没有打开的连接池与断开的数据库抛出同一类错误。
        update = partial(update_health, Database("dbname=missing"), gauges)
        async with background(repeat("采集健康指标", update, 0.01)):
            for _ in range(2):
                gauges.latest = {"actions_manual": 2.0}
                await asyncio.sleep(0.05)
                assert gauges.latest == {}

    asyncio.run(scenario())


def _record(message: str, **extra: Any) -> dict[str, Any]:
    """格式化一条日志。

    Args:
        message: 日志内容。
        extra: 绑定的日志字段。

    Returns:
        解析后的日志。
    """
    formatter = JsonFormatter(Redactor(["s3cret/token+value"]))
    record = logging.LogRecord("app", logging.INFO, __file__, 1, message, None, None)
    with bind_log_context(**extra):
        content: dict[str, Any] = json.loads(formatter.format(record))
        return content


def test_logs_carry_identifiers_and_hide_credentials() -> None:
    """日志带有任务编号；凭据及其常见编码被遮盖；没有登记的字段不会写入。"""
    encoded = base64.b64encode(b"s3cret/token+value").decode()
    message = f"Bearer s3cret/token+value, {encoded}, s3cret%2Ftoken%2Bvalue"
    record = _record(message, run_id="r-1", credential="abc")
    assert record["run_id"] == "r-1"
    assert "credential" not in record
    assert record["message"].count("[REDACTED]") == 3
    assert "s3cret" not in record["message"]


# 在独立进程中运行：观测后端的地址没有服务监听。
_UNREACHABLE = """
import asyncio, json, os, time
from uuid import uuid4
os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = "http://127.0.0.1:9"
from agentweft.adapters.observability import configure_export
stop = configure_export("probe", "1")
from tests.notices import Notices

async def main():
    notices = Notices(always="好")
    bench = await notices.bench()
    times = []
    for _ in range(300):
        started = time.perf_counter()
        question = {"text": "问"}
        await bench.invoke("notice-ask", question, notices.principal(), session_id=uuid4())
        times.append(time.perf_counter() - started)
    return sorted(times)

times = asyncio.run(main())
started = time.perf_counter()
stop()
print(json.dumps({"p99_ms": times[296] * 1000, "stop_s": time.perf_counter() - started}))
"""


# 在独立进程中运行：真实的接口命令，只替换平台、应用与发送剩余数据的函数。
_STOPPED = """
import argparse, os, threading
from types import SimpleNamespace
import agentweft.__main__ as command

async def app(scope, receive, send):
    while (await receive())["type"] != "lifespan.shutdown":
        await send({"type": "lifespan.startup.complete"})
        print("ready", flush=True)
    await send({"type": "lifespan.shutdown.complete"})

app.state = SimpleNamespace(backend=SimpleNamespace(stopping=threading.Event()))
os.environ["AGENTWEFT_DSN"] = "x"
command.observe = lambda _: lambda: print("sent", flush=True)
command.load_platform = lambda _: None
command.create_app = lambda *_: app
command.run_api(argparse.Namespace(platform="x", host="127.0.0.1", port=0, uds=None, drain=1))
"""


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_remaining_data_is_sent_when_asked_to_stop(number: signal.Signals) -> None:
    """部署平台用 SIGTERM 停止接口进程，退出前同样要发送剩余的链路与指标。"""
    with subprocess.Popen(
        [sys.executable, "-c", _STOPPED],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        assert process.stdout is not None
        assert process.stdout.readline() == "ready\n"
        # 等到服务开始处理信号。
        time.sleep(0.5)
        process.send_signal(number)
        output = process.communicate(timeout=10)[0]
    assert output == "sent\n"
    if number is signal.SIGTERM:
        assert process.returncode == 0


def test_stopping_waits_for_the_longest_short_request() -> None:
    """没有指定等待时间时按短请求的时限推算；长任务由 Worker 执行，不影响接口进程。"""
    platform = Notices().platform
    applications = platform.catalog.applications
    for wall_s, expected in ((1, 20), (120, 125)):
        for name, item in applications.items():
            limit = wall_s if item.mode is Mode.INLINE else 9000
            budget = Budget(wall_s=limit, tool_calls=1)
            applications[name] = dataclasses.replace(item, budget=budget)
        assert drain_s(platform) == expected


@pytest.mark.parametrize(
    ("variable", "spans", "measures"),
    [
        ("OTEL_EXPORTER_OTLP_ENDPOINT", True, True),
        ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", True, False),
        ("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", False, True),
        ("UNRELATED", False, False),
    ],
)
def test_only_configured_signals_are_sent(
    monkeypatch: pytest.MonkeyPatch, variable: str, spans: bool, measures: bool
) -> None:
    """只配置链路地址时不发送指标，反之亦然；否则会不断向默认的本机地址发送并失败。"""
    created = []
    for name in ("OTLPSpanExporter", "OTLPMetricExporter"):
        real = getattr(observability, name)

        def create(name: str = name, real: Any = real) -> Any:
            """记录创建了哪个发送者。"""
            created.append(name)
            return real()

        monkeypatch.setattr(observability, name, create)
    # 全局配置每个进程只能设置一次，这里只看创建了哪些发送者。
    monkeypatch.setattr("opentelemetry.trace.set_tracer_provider", id)
    monkeypatch.setattr("opentelemetry.metrics.set_meter_provider", id)
    monkeypatch.setenv(variable, "http://127.0.0.1:9")
    observability.configure_export("probe", "1")
    expected = [("OTLPSpanExporter", spans), ("OTLPMetricExporter", measures)]
    assert created == [name for name, wanted in expected if wanted]


def test_one_request_makes_one_trace(dsn: Callable[[str], str], observed: Observed) -> None:
    """一次请求只产生一条链路。FastAPI 自带的链路默认开启，会另外多出一条没有步骤的。"""

    async def scenario() -> None:
        """访问一次存活检查。"""
        async with Notices().stack(dsn) as stack:
            before = observed.count()
            assert (await stack.client("alice").get("/healthz")).status_code == 200
            assert observed.count() == before + 1

    asyncio.run(scenario())


def test_unreachable_backend_does_not_affect_requests() -> None:
    """观测后端不可用时请求全部成功且不等待它，进程也能在限定时间内退出。"""
    done = subprocess.run(
        [sys.executable, "-c", _UNREACHABLE], capture_output=True, text=True, check=True
    )
    result = json.loads(done.stdout.splitlines()[-1])
    assert result["p99_ms"] < 200
    assert result["stop_s"] < 6
