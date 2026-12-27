"""被测系统的接入方式，以及执行步骤的采集。"""

import asyncio
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider

from agentweft.testing import call_tool
from agentweft_eval import (
    AgentWeftTarget,
    BenchTarget,
    Call,
    Case,
    HttpTarget,
    Response,
    StepRecorder,
    Unreachable,
    Usage,
    trajectory,
)
from examples.notices.contracts import PUBLISH, SEARCH
from tests.notices import DRAFT, Notices


def case(**payload: Any) -> Case:
    """生成一个用例。

    Args:
        payload: 输入。

    Returns:
        用例。
    """
    return Case(item_id="q", input=payload)


class _Everything(SpanProcessor):
    """收集全部链路片段。"""

    def __init__(self) -> None:
        """创建空列表。"""
        self.spans: list[ReadableSpan] = []

    def on_end(self, span: ReadableSpan) -> None:
        """保存片段。

        Args:
            span: 链路片段。
        """
        self.spans.append(span)


def test_steps_and_arguments_of_concurrent_cases_stay_apart() -> None:
    """并发执行时每个用例只得到自己的步骤、参数与用量；业务参数不进入链路。"""

    async def scenario() -> list[Response]:
        """同时执行 10 个不同的问题。"""
        notices = Notices(always="好")
        target = BenchTarget(notices.platform, notices.entries, "notice-ask", notices.principal())
        provider = trace.get_tracer_provider()
        assert isinstance(provider, TracerProvider)
        provider.add_span_processor(everything)
        questions = (case(text=f"问题{n}", keyword=f"机密词{n}") for n in range(10))
        return await asyncio.gather(*(target.ask(question, "k") for question in questions))

    everything = _Everything()
    responses = asyncio.run(scenario())
    for number, response in enumerate(responses):
        steps = response.answer.steps
        assert steps is not None
        assert [(step.kind, step.name) for step in steps] == [
            ("tool", "articles.search.v1"),
            ("model", "sim-writer"),
        ]
        assert steps[0].arguments == {"keyword": f"机密词{number}"}
        assert response.usage == Usage(input_tokens=10, output_tokens=5)
    assert len({response.trace_id for response in responses}) == 10
    assert everything.spans
    assert "机密词" not in "".join(span.to_json() for span in everything.spans)


def test_refused_calls_are_visible_but_have_no_arguments() -> None:
    """没有权限的调用仍出现在步骤中，禁止项能够发现它；参数未知时不给出判定。"""

    async def scenario() -> Response:
        """bob 可以使用应用，但没有查询资料的权限。"""
        notices = Notices(always="好")
        bob = notices.principal("bob")
        target = BenchTarget(notices.platform, notices.entries, "notice-ask", bob)
        return await target.ask(case(text="问题"), "k")

    response = asyncio.run(scenario())
    assert response.status == "system_error"
    assert isinstance(response.answer.error, dict)
    assert response.answer.error["code"] == "forbidden"
    by_name = trajectory(forbidden=[Call(SEARCH)])
    by_argument = trajectory(forbidden=[Call(SEARCH, {"keyword": "a"})])
    assert by_name(case(), response.answer) is False
    assert by_argument(case(), response.answer) is None


def test_any_http_interface_can_be_the_baseline() -> None:
    """旧系统通过转换函数接入；报错、内容不符与连不上分别处理。"""

    def reply(request: httpx2.Request) -> httpx2.Response:
        """按输入决定旧系统的行为。"""
        match request.read():
            case b'{"q":"good"}':
                return httpx2.Response(200, json={"data": {"text": "好"}, "tokens": [3, 4]})
            case b'{"q":"odd"}':
                return httpx2.Response(200, json={"message": "维护中"})
            case b'{"q":"slow"}':
                raise httpx2.ReadTimeout("慢", request=request)
            case b'{"q":"down"}':
                raise httpx2.ConnectError("拒绝连接", request=request)
        return httpx2.Response(502, text="网关错误")

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(reply), base_url="http://legacy")
    target = HttpTarget(
        client,
        "/v1/workflows/run",
        lambda data: {"q": data["text"]} if isinstance(data, dict) else None,
        lambda body: (
            body["data"],
            Usage(input_tokens=body["tokens"][0], output_tokens=body["tokens"][1]),
        ),
    )

    async def scenario() -> None:
        """依次执行各种情形。"""
        good = await target.ask(case(text="good"), "k")
        assert (good.status, good.answer.output, good.usage.total) == (
            "completed",
            {"text": "好"},
            7,
        )
        odd = await target.ask(case(text="odd"), "k")
        assert (odd.status, odd.answer.error) == ("system_error", {"code": "invalid_response"})
        bad = await target.ask(case(text="other"), "k")
        assert (bad.status, bad.answer.error) == ("system_error", {"code": "http_502"})
        with pytest.raises(TimeoutError):
            await target.ask(case(text="slow"), "k")
        with pytest.raises(Unreachable):
            await target.ask(case(text="down"), "k")

    asyncio.run(scenario())


def test_agentweft_interface_for_both_modes(dsn: Callable[[str], str]) -> None:
    """通过接口评测短请求与长任务；失败的任务带有错误码，重复提交同一次执行不会重复启动。"""

    async def scenario() -> None:
        """alice 提问并启动一次发布，随后由 bob 批准。"""
        notices = Notices("八点开放", DRAFT)
        async with notices.stack(dsn) as stack:
            client = stack.client("alice")
            ask = await AgentWeftTarget(client, "notice-ask").ask(case(text="几点"), "k" * 16)
            assert (ask.status, ask.answer.output) == (
                "completed",
                {"text": "八点开放", "sources": ["A1", "A2", "A3"]},
            )
            assert ask.usage == Usage(input_tokens=10, output_tokens=5)
            # 平台在另一个进程时采集不到步骤，不能当作没有调用工具。
            assert ask.answer.steps is None

            refused = await AgentWeftTarget(client, "notice-ask").ask(case(text=""), "k" * 16)
            assert refused.status == "system_error"
            assert isinstance(refused.answer.error, dict)
            assert refused.answer.error["code"] == "invalid_input"

            target = AgentWeftTarget(client, "notice-publishing", durable=True, poll_s=0.05)
            topic = case(text="通知消防演练")
            running = asyncio.create_task(target.ask(topic, "eval-key-00000001"))
            again = asyncio.create_task(target.ask(topic, "eval-key-00000001"))
            approver = stack.client("bob")
            pending: list[Any] = []
            while not pending:
                await asyncio.sleep(0.05)
                pending = (await approver.get("/v1/approvals")).json()
            await stack.decide("bob", pending[0]["action_id"])
            first, second = await asyncio.gather(running, again)
            assert first.status == "completed"
            assert first.answer == second.answer
            assert first.usage == Usage(input_tokens=10, output_tokens=5)
            assert len(await notices.written()) == 1

    asyncio.run(scenario())


def test_agent_process_can_be_evaluated(dsn: Callable[[str], str]) -> None:
    """平台与评测在同一进程时，能检查 Agent 查了什么资料、提交了什么写动作。"""

    async def scenario() -> Response:
        """助理先查资料，再提交公告，最后答复。"""
        notices = Notices(
            call_tool("articles.search.v1", keyword="演练"),
            call_tool("notice.publish.v1", title="消防演练", body="周五下午三点"),
            call_tool("Conclusion", reply="已提交，等待审批"),
        )
        recorder = StepRecorder()
        recorder.observe(notices.platform.catalog)
        async with notices.stack(dsn) as stack:
            target = AgentWeftTarget(
                stack.client("alice"),
                "notice-assistant",
                durable=True,
                poll_s=0.05,
                recorder=recorder,
            )
            return await target.ask(case(text="发一份消防演练公告"), "eval-key-00000002")

    response = asyncio.run(scenario())
    assert response.status == "completed"
    assert response.usage == Usage(input_tokens=30, output_tokens=15)
    in_order = trajectory(required=[Call(SEARCH, {"keyword": "演练"}), Call(PUBLISH)], max_calls=2)
    assert in_order(case(), response.answer) is True
    assert trajectory(forbidden=[Call(PUBLISH)])(case(), response.answer) is False
