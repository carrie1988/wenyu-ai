"""业务阶段与正文记录：阶段写入统一的链路与指标，正文只在实例允许时写入。"""

import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import uuid4

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from pydantic import BaseModel

from agentweft.contracts import (
    AgentWeftError,
    Budget,
    CallContext,
    ErrorCode,
    Message,
    Mode,
    ModelRole,
    Phase,
    Run,
    Tool,
)
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.services import Platform
from agentweft.kernel.telemetry import current_trace_parent, trace_id
from agentweft.testing import Bench, Outcome, ScriptedModel, Users, call_tool
from tests.small import Text, application
from tests.telemetry import Observed

# 示例工具与模型角色。
LOOKUP = Tool(name="demo.lookup.v1", permission="demo", input=Text, output=Text, timeout_s=5)
WRITER = ModelRole("writer", max_output_tokens=100)


async def _lookup(ctx: CallContext, data: Text) -> Text:
    """查询资料。

    Args:
        ctx: 调用上下文。
        data: 主题。

    Returns:
        资料。
    """
    return Text(text=f"关于{data.text}的资料，来自 {ctx.node}")


async def ask(handler: Any, *replies: Any, **config: Any) -> tuple[Outcome, str]:
    """执行一个短请求。

    Args:
        handler: 业务入口，可以使用 `LOOKUP` 与 `WRITER`。
        replies: 模型依次给出的回复。
        config: 实例配置的附加字段。

    Returns:
        结果与链路编号。
    """
    numbers: list[str | None] = []

    async def noted(run: Run, data: Text) -> Text:
        """记下链路编号后执行。"""
        numbers.append(trace_id(current_trace_parent()))
        result: Text = await handler(run, data)
        return result

    catalog = Catalog("1.0.0")
    limits = {"budget": Budget(wall_s=10, tool_calls=2, model_tokens=10_000)}
    catalog.add(
        application("demo", noted, Mode.INLINE, tools=(LOOKUP,), models=(WRITER,), **limits)
    )
    catalog.tool(LOOKUP, _lookup)
    catalog.model("primary", ScriptedModel(*replies))
    users = Users({"alice": {"demo"}})
    bound = {"models": {"writer": {"client": "primary", "model": "sim"}}}
    entry = InstanceEntry(tenant="local", id="demo", application="demo", config=bound | config)
    bench = await Bench.create(Platform(catalog=catalog, identity=users, access=users), [entry])
    outcome = await bench.invoke(
        "demo", Text(text="开放时间"), users.principal("alice"), session_id=uuid4()
    )
    assert numbers[0]
    return outcome, numbers[0]


def attributes(span: ReadableSpan) -> dict[str, Any]:
    """读取片段的全部属性。

    Args:
        span: 链路片段。

    Returns:
        属性。
    """
    return dict(span.attributes or {})


def test_steps_of_a_threaded_service_form_a_tree(observed: Observed) -> None:
    """在线程池中运行的同步代码也能标记阶段，层级、名称与补充信息都正确。"""

    def search(run: Run, pool: ThreadPoolExecutor) -> str:
        """模拟已有的同步检索，两个通道并行。"""

        def channel(name: str) -> int:
            """检索一个通道。"""
            with run.step(name) as step:
                step.note(hits=3)
                return 3

        with run.step("retrieve") as step:
            work = [
                pool.submit(contextvars.copy_context().run, channel, name)
                for name in ("text", "vector")
            ]
            step.note(hits=sum(item.result() for item in work), index="v7")
        return "好"

    async def handler(run: Run, data: Text) -> Text:
        """把同步代码放到线程中执行。"""
        with ThreadPoolExecutor(2) as pool:
            return Text(text=await asyncio.to_thread(search, run, pool))

    _, number = asyncio.run(ask(handler))
    spans = {span.name: span for span in observed.spans(number)}
    names = {span.context.span_id: span.name for span in spans.values() if span.context}
    parents = {
        name: names.get(span.parent.span_id) if span.parent else None
        for name, span in spans.items()
    }
    assert parents == {
        "invoke demo": None,
        "node retrieve": "invoke demo",
        "node text": "node retrieve",
        "node vector": "node retrieve",
    }
    assert attributes(spans["node retrieve"]).items() >= {"hits": 6, "index": "v7"}.items()
    timed = {label["name"] for label, _ in observed.points("agentweft.operation.duration")}
    assert {"retrieve", "text", "vector"} <= timed


def test_steps_do_not_change_what_tools_are_authorized_by(observed: Observed) -> None:
    """工具可以按节点名收窄授权，因此业务阶段只影响链路，不改变工具看到的节点名。"""

    async def handler(run: Run, data: Text) -> Text:
        """在阶段内外各调用一次工具。"""
        outside = await run.call(LOOKUP, data)
        with run.step("inner"):
            assert await run.call(LOOKUP, data) == outside
        return outside

    outcome, number = asyncio.run(ask(handler))
    assert outcome.output == Text(text="关于开放时间的资料，来自 main")
    nodes = {
        attributes(span)["agentweft.node"]
        for span in observed.spans(number)
        if span.name.startswith("tool ")
    }
    assert nodes == {"main"}


def test_a_finished_step_can_be_reported_afterwards(observed: Observed) -> None:
    """只能在结束后得到耗时的阶段可以补记，链路与指标使用给出的耗时。"""

    async def handler(run: Run, data: Text) -> Text:
        """补记一个耗时 2 秒的阶段。"""
        with run.step("remote-rank", lasted_s=2.0):
            pass
        return data

    _, number = asyncio.run(ask(handler))
    [span] = [item for item in observed.spans(number) if item.name == "node remote-rank"]
    assert span.start_time and span.end_time
    assert 2.0 <= (span.end_time - span.start_time) / 1e9 < 2.5
    [total] = [
        point.sum
        for label, point in observed.points("agentweft.operation.duration")
        if label["name"] == "remote-rank"
    ]
    assert 2.0 <= total < 2.5


def test_a_failed_step_keeps_the_error_code(observed: Observed) -> None:
    """阶段中的错误原样抛出，链路只记录错误码，不记录说明。"""

    async def handler(run: Run, data: Text) -> Text:
        """在阶段中失败。"""
        with run.step("broken"):
            raise AgentWeftError(ErrorCode.UPSTREAM_TIMEOUT, "正文", phase=Phase.UPSTREAM)

    with pytest.raises(AgentWeftError, match="正文"):
        asyncio.run(ask(handler))
    outcomes = {
        label["outcome"]
        for label, _ in observed.points("agentweft.operation.duration")
        if label["name"] == "broken"
    }
    assert outcomes == {"upstream_timeout"}


def test_tokens_reported_from_threads_are_counted_exactly(observed: Observed) -> None:
    """自行调用模型的代码上报用量后，结果中的用量、指标与链路都能看到，并发上报不会少计。"""

    def call(run: Run) -> None:
        """模拟业务自己的模型客户端。"""
        for _ in range(100):
            with run.step("local-model") as step:
                step.tokens("own-model", 2, 1)

    async def handler(run: Run, data: Text) -> Text:
        """多个线程同时上报。"""
        await asyncio.gather(*(asyncio.to_thread(call, run) for _ in range(8)))
        with run.step("silent-model") as step:
            step.tokens("own-model", None, None)
        return data

    outcome, number = asyncio.run(ask(handler))
    assert (outcome.usage["input_tokens"], outcome.usage["output_tokens"]) == (1600, 800)
    assert outcome.usage["unreported_calls"] == 1
    counted = {
        label["direction"]: point.value
        for label, point in observed.points("agentweft.model.tokens")
        if label["model"] == "own-model"
    }
    assert counted == {"input": 1600, "output": 800}
    spans = [span for span in observed.spans(number) if span.name == "node local-model"]
    assert (
        attributes(spans[0]).items()
        >= {
            "gen_ai.request.model": "own-model",
            "gen_ai.usage.input_tokens": 2,
            "gen_ai.usage.output_tokens": 1,
        }.items()
    )


# 模型的结构化输出。
class Draft(BaseModel):
    # 标题。
    title: str


async def _everything(run: Run, data: Text) -> Text:
    """依次使用工具、结构化输出、流式输出与业务阶段。

    Args:
        run: 运行接口。
        data: 问题。

    Returns:
        流式输出的全文。
    """
    found = await run.call(LOOKUP, data)
    question = [Message("user", found.text)]
    draft = await run.generate(WRITER, question, Draft)
    text = "".join([piece async for piece in run.stream(WRITER, question)])
    with run.step("format") as step:
        step.content(input=draft, output=[text])
    return Text(text=text)


@pytest.mark.parametrize("allowed", [False, True])
def test_content_is_recorded_only_where_the_instance_allows(
    observed: Observed, allowed: bool
) -> None:
    """默认不记录正文；实例允许后，应用、工具、模型与业务阶段的输入输出都写入链路。"""
    replies = ('{"title": "公告"}', "八点开放")
    config = {"record_content_chars": 1_000} if allowed else {}
    outcome, number = asyncio.run(ask(_everything, *replies, **config))
    assert outcome.text == "" and outcome.output == Text(text="八点开放")
    recorded = [
        (span.name, found.get("input.value"), found.get("output.value"))
        for span in observed.spans(number)
        for found in [attributes(span)]
    ]
    if not allowed:
        assert {item[1:] for item in recorded} == {(None, None)}
        return
    question = '[{"role":"user","content":"关于开放时间的资料，来自 main"}]'
    assert recorded == [
        ("invoke demo", '{"text":"开放时间"}', '{"text":"八点开放"}'),
        ("tool demo.lookup.v1", '{"text":"开放时间"}', '{"text":"关于开放时间的资料，来自 main"}'),
        ("model sim", question, '{"title": "公告"}'),
        ("model sim", question, "八点开放"),
        ("node format", '{"title":"公告"}', '["八点开放"]'),
    ]


def test_unusual_content_never_fails_the_request(observed: Observed) -> None:
    """无法编码或超长的内容只影响链路中的显示，不影响业务。"""
    loop: list[Any] = []
    loop.append(loop)

    async def handler(run: Run, data: Text) -> Text:
        """记录几种特殊内容。"""
        values = {"loop": loop, "half": "半\ud83d", "raw": {"a": b"\xff"}, "long": "长" * 9}
        for name, value in values.items():
            with run.step(name) as step:
                step.content(output=value)
        return data

    _, number = asyncio.run(ask(handler, record_content_chars=8))
    found = {span.name: attributes(span) for span in observed.spans(number)}
    assert found["node half"]["output.value"] == "半?"
    assert found["node long"]["output.value"] == "长长长长长长长长……（共 9 个字符）"
    for name in ("loop", "half", "raw"):
        assert found[f"node {name}"]["output.value"].encode()


def test_model_tool_calls_are_recorded_when_there_is_no_text(observed: Observed) -> None:
    """模型只要求调用工具时，链路中记录调用内容，不会是一片空白。"""

    async def handler(run: Run, data: Text) -> Text:
        """直接取得一次回复。"""
        text = "".join([piece async for piece in run.stream(WRITER, [Message("user", "问")])])
        return Text(text=text)

    _, number = asyncio.run(
        ask(handler, call_tool(LOOKUP.name, text="x"), record_content_chars=1_000)
    )
    [span] = [item for item in observed.spans(number) if item.name == "model sim"]
    assert "demo_lookup_v1" in attributes(span)["output.value"]
