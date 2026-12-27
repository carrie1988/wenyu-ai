"""Agent 使用的模型：计入预算与并发，同时不丢失模型与 Deep Agents 自身的能力。"""

import asyncio
import json
from collections.abc import Callable, Sequence
from typing import Any

import httpx2
import pytest
from deepagents import create_deep_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from pydantic import BaseModel, SecretStr

from agentweft.adapters.chat_model import kernel_model
from agentweft.adapters.deepagents import AgentSpec, run_agent
from agentweft.adapters.langchain_models import LangChainModel
from agentweft.adapters.langgraph import run_graph
from agentweft.contracts import (
    AgentWeftError,
    Budget,
    ErrorCode,
    Mode,
    ModelReply,
    ModelRequest,
    ModelRole,
    Phase,
    Run,
    Tool,
    ToolCallRequest,
)
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.services import Platform
from agentweft.testing import Bench, Outcome, ScriptedModel, Users, call_tool
from tests.small import Text, application

# 测试使用的模型角色。
ROLE = ModelRole(name="writer", max_output_tokens=500)
# 一个工具的定义。
ADD = {
    "type": "function",
    "function": {"name": "add", "description": "加", "parameters": {"type": "object"}},
}


async def _lookup(ctx: Any, data: Text) -> Text:
    """返回查到的内容。

    Args:
        ctx: 调用上下文。
        data: 关键词。

    Returns:
        内容。
    """
    return Text(text=f"查到{data.text}")


# 只读工具，需要单独的权限。
LOOKUP = Tool(
    name="lookup.v1",
    description="查资料",
    permission="lookup",
    input=Text,
    output=Text,
    timeout_s=5,
    model_view=lambda item: item,
)


def _invoke(
    handler: Any, client: Any, *, tokens: int = 10_000, permissions: Sequence[str] = ("lookup",)
) -> Outcome:
    """在内存中执行一个使用模型的短请求。

    Args:
        handler: 业务入口。
        client: 模型服务。
        tokens: 令牌预算。
        permissions: 用户在 `demo` 之外的权限。

    Returns:
        结果、用量与事件。
    """
    catalog, users = Catalog("1"), Users({"alice": {"demo", *permissions}})
    budget = Budget(wall_s=30, tool_calls=5, model_tokens=tokens)
    app = application("echo", handler, Mode.INLINE, models=(ROLE,), tools=(LOOKUP,), budget=budget)
    catalog.add(app)
    catalog.model("primary", client)
    catalog.tool(LOOKUP, _lookup)
    config = {"models": {"writer": {"client": "primary", "model": "claude-sonnet-4-5"}}}
    entry = InstanceEntry(tenant="local", id="echo", application="echo", config=config)
    platform = Platform(catalog=catalog, identity=users, access=users)

    async def scenario() -> Outcome:
        """创建测试台并执行。"""
        bench = await Bench.create(platform, [entry])
        return await bench.invoke("echo", {"text": "问"}, users.principal("alice"))

    return asyncio.run(scenario())


def _anthropic(*replies: dict[str, Any] | httpx2.Response) -> tuple[LangChainModel, list[Any]]:
    """创建访问模拟服务的 Anthropic 模型。

    Args:
        replies: 依次返回的内容。

    Returns:
        模型服务，以及它收到的请求正文。
    """
    received: list[Any] = []
    remaining = list(replies)

    def respond(request: httpx2.Request) -> httpx2.Response:
        """记录请求并返回下一个回复。"""
        received.append(json.loads(request.content))
        reply = remaining.pop(0)
        if isinstance(reply, httpx2.Response):
            return reply
        common = {"id": "m", "type": "message", "role": "assistant", "model": "claude"}
        usage = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 30}
        return httpx2.Response(
            200, json={**common, "stop_reason": "end_turn", "usage": usage, **reply}
        )

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))

    def create(request: ModelRequest) -> ChatAnthropic:
        """根据请求创建模型。"""
        return ChatAnthropic(
            model_name=request.model,
            max_tokens_to_sample=request.max_output_tokens,
            timeout=request.timeout_s,
            stop=None,
            max_retries=0,
            api_key=SecretStr("x"),
            http_async_client=http,
        )

    return LangChainModel(create), received


def _words(text: str) -> dict[str, Any]:
    """生成一段文字回复。

    Args:
        text: 文字。

    Returns:
        Anthropic 协议的回复内容。
    """
    return {"content": [{"type": "text", "text": text}]}


def test_provider_features_survive_the_governance() -> None:
    """模型仍是原类型的实例：提示词缓存照常启用，图片与推理内容不丢失，用量计入预算。"""
    thinking = {"type": "thinking", "thinking": "先想想", "signature": "s"}
    client, received = _anthropic({"content": [thinking, {"type": "text", "text": "好"}]})
    picture = {"type": "image", "base64": "aGk=", "mime_type": "image/png"}

    async def handler(run: Run, data: Text) -> Text:
        """用带图片的消息执行 Agent。"""
        model = kernel_model(run, ROLE)
        assert isinstance(model, ChatAnthropic)
        agent = create_deep_agent(model=model, checkpointer=False)
        message = HumanMessage([{"type": "text", "text": data.text}, picture])
        final = await run_graph(run, agent, {"messages": [message]}, max_steps=50)
        reply = final["messages"][-1]
        assert reply.content[0]["thinking"] == "先想想"
        assert reply.usage_metadata["input_token_details"]["cache_read"] == 30
        assert reply.response_metadata["stop_reason"] == "end_turn"
        return Text(text=reply.text)

    outcome = _invoke(handler, client)
    assert outcome.output == Text(text="好")
    # 输入令牌包含命中缓存的部分。
    assert (outcome.usage["input_tokens"], outcome.usage["output_tokens"]) == (130, 20)
    body = json.dumps(received[0])
    assert "cache_control" in body and "aGk=" in body
    assert "task" in {tool["name"] for tool in received[0]["tools"]}


def test_history_is_compacted_when_the_model_reports_overflow() -> None:
    """服务报告内容过长时，Deep Agents 能认出这个错误，压缩历史后继续，而不是让任务失败。"""
    problem = {"type": "error", "error": {"type": "invalid_request_error"}}
    problem["error"]["message"] = "prompt is too long: 300000 tokens > 200000 maximum"  # type: ignore[index]
    client, received = _anthropic(
        httpx2.Response(400, json=problem), _words("摘要内容"), _words("完成")
    )

    async def handler(run: Run, data: Text) -> Text:
        """带着较长的历史执行 Agent。"""
        agent = create_deep_agent(model=kernel_model(run, ROLE), checkpointer=False)
        history: list[Any] = [
            kind(f"第{index}条" + "长" * 2_000)
            for index in range(20)
            for kind in (HumanMessage, AIMessage)
        ]
        state = {"messages": [*history, HumanMessage(data.text)]}
        final = await run_graph(run, agent, state, max_steps=50)
        return Text(text=final["messages"][-1].text)

    assert _invoke(handler, client).output == Text(text="完成")
    assert len(received) == 3
    assert "摘要内容" in json.dumps(received[2], ensure_ascii=False)


def test_token_budget_covers_native_models() -> None:
    """令牌用完后不再调用原生模型。"""
    client, received = _anthropic(_words("一"), _words("二"))

    async def handler(run: Run, data: Text) -> Text:
        """连续调用两次。"""
        model = kernel_model(run, ROLE)
        await model.ainvoke("一")
        await model.ainvoke("二")
        return data

    with pytest.raises(AgentWeftError) as caught:
        _invoke(handler, client, tokens=120)
    assert caught.value.code is ErrorCode.BUDGET_EXHAUSTED
    assert len(received) == 1


def test_native_model_streams_and_narrates() -> None:
    """流式片段原样返回，同时作为任务事件发送；没有工具的内部调用不发送。"""
    words = GenericFakeChatModel(messages=iter([AIMessage("你 好"), AIMessage("摘要")]))

    async def handler(run: Run, data: Text) -> Text:
        """先带工具流式调用，再不带工具调用。"""
        model = kernel_model(run, ROLE, narrated=True)
        pieces = [item async for item in model.bind(tools=[ADD]).astream("问")]
        assert all(isinstance(item, AIMessageChunk) for item in pieces)
        assert len(pieces) > 1
        await model.ainvoke("压缩")
        return Text(text="".join(item.text for item in pieces))

    outcome = _invoke(handler, LangChainModel(lambda _: words))
    assert outcome.output == Text(text="你 好")
    assert outcome.text == "你 好"


def test_changes_to_the_model_take_effect_and_sync_calls_are_refused() -> None:
    """Agent 库复制模型并修改字段后，按新的字段调用；同步调用会绕过预算，因此拒绝。"""
    client, received = _anthropic(_words("好"))

    async def handler(run: Run, data: Text) -> Text:
        """修改输出上限后调用。"""
        model = kernel_model(run, ROLE, context_tokens=9_000)
        assert model.profile and model.profile["max_input_tokens"] == 9_000
        await model.model_copy(update={"max_tokens": 7}).ainvoke("问")
        for call in (model.invoke, lambda text: list(model.stream(text))):
            with pytest.raises(NotImplementedError):
                call("问")
        return data

    _invoke(handler, client)
    assert received[0]["max_tokens"] == 7


def test_contract_models_carry_everything_the_protocol_offers() -> None:
    """使用框架契约的模型服务时，停止词、指定工具与其他参数能传下去，停止原因与推理能传回来。"""
    client = ScriptedModel(ModelReply("半句", (), 3, 2, finish_reason="length", reasoning="想过"))
    choice: Any = {"type": "function", "function": {"name": "add"}}

    async def handler(run: Run, data: Text) -> Text:
        """带着各种参数调用一次。"""
        bound = kernel_model(run, ROLE).bind(
            tools=[ADD], tool_choice=None, parallel_tool_calls=False, seed=7
        )
        reply = await bound.ainvoke("问", stop=["结束"])
        assert reply.response_metadata["finish_reason"] == "length"
        assert reply.additional_kwargs["reasoning_content"] == "想过"
        assert reply.usage_metadata and reply.usage_metadata["total_tokens"] == 5
        return Text(text=reply.text)

    assert _invoke(handler, client).output == Text(text="半句")
    options = client.requests[0].options
    assert options == {"parallel_tool_calls": False, "seed": 7, "stop": ["结束"]}

    picked = ScriptedModel(call_tool("add"))

    async def pick(run: Run, data: Text) -> Text:
        """指定必须调用的工具。"""
        await kernel_model(run, ROLE).bind_tools([ADD], tool_choice=choice).ainvoke("问")
        return data

    _invoke(pick, picked)
    assert picked.requests[0].tool_required
    assert picked.requests[0].options == {"tool_choice": choice}


@pytest.mark.parametrize("narrated", [False, True])
def test_invalid_arguments_are_corrected_before_the_agent_sees_them(narrated: bool) -> None:
    """参数不是 JSON 对象时，模型有机会改正；流式发送时也一样。"""
    broken = ModelReply("", (ToolCallRequest("a", "add", "[1]"),), 1, 1)
    client = ScriptedModel(broken, "想好了")

    async def handler(run: Run, data: Text) -> Text:
        """带工具调用一次。"""
        model = kernel_model(run, ROLE, narrated=narrated)
        return Text(text=(await model.bind_tools([ADD]).ainvoke("问")).text)

    outcome = _invoke(handler, client)
    assert outcome.output == Text(text="想好了")
    told = [str(item.messages[-1]["content"]) for item in client.requests[1:]]
    assert "JSON" in told[0]
    assert outcome.text == ("想好了" if narrated else "")


def test_tools_hidden_from_the_model_can_still_be_called() -> None:
    """上游可能只告诉模型一部分工具，因此没有限制工具时，不拦截没有列出的名称。"""

    async def handler(run: Run, data: Text) -> Text:
        """带工具调用一次。"""
        reply = await kernel_model(run, ROLE).bind_tools([ADD]).ainvoke("问")
        return Text(text=reply.tool_calls[0]["name"])

    assert _invoke(handler, ScriptedModel(call_tool("sub"))).output == Text(text="sub")


def test_framework_errors_keep_their_code() -> None:
    """模型服务给出的错误码原样到达 Agent，据此才能决定是否改用备用模型。"""
    refused = AgentWeftError(ErrorCode.UPSTREAM_REJECTED, "拒绝", phase=Phase.UPSTREAM)

    async def handler(run: Run, data: Text) -> Text:
        """调用一次。"""
        return Text(text=(await kernel_model(run, ROLE).ainvoke("问")).text)

    with pytest.raises(AgentWeftError) as caught:
        _invoke(handler, ScriptedModel(refused))
    assert (caught.value.code, caught.value.phase) == (refused.code, Phase.UPSTREAM)


# 自主节点的结论。
class Conclusion(BaseModel):
    # 结论。
    reply: str


def _open_agent(**building: Any) -> Callable[..., Any]:
    """生成执行自主节点的业务入口，不收窄 Deep Agents 的能力。

    Args:
        building: 传给 `create_deep_agent` 的其他参数。

    Returns:
        业务入口。
    """
    spec = AgentSpec(role=ROLE, instructions="助理", tools=(LOOKUP,), output=Conclusion)

    async def handler(run: Run, data: Text) -> Text:
        """执行自主节点。"""
        return Text(text=(await run_agent(run, spec, data.text, **building)).output.reply)

    return handler


def test_agent_keeps_builtin_abilities_by_default() -> None:
    """自主节点默认可以委派子 Agent 与使用内存文件，但不能执行命令；子 Agent 能用声明的工具。"""
    delegate = call_tool("task", description="查资料", subagent_type="reviewer")
    client = ScriptedModel(
        call_tool("write_file", file_path="/a.txt", content="记录"),
        delegate,
        call_tool("lookup.v1", text="资料"),
        "子结论",
        call_tool("Conclusion", reply="完成"),
    )
    reviewer = {"name": "reviewer", "description": "审查", "system_prompt": "审查员"}
    outcome = _invoke(_open_agent(subagents=[reviewer]), client)
    assert outcome.output == Text(text="完成")
    visible = {str(tool["function"]["name"]) for tool in client.requests[0].tools}  # type: ignore[index,call-overload]
    assert {"task", "read_file", "lookup_v1", "Conclusion"} <= visible
    assert "execute" not in visible
    assert "查到资料" in str(client.requests[3].messages[-1])
    assert outcome.usage["tool_calls"] == 1


def test_subagents_cannot_get_around_permissions() -> None:
    """子 Agent 使用没有权限的工具时，整个任务以“无权限”结束。"""
    client = ScriptedModel(
        call_tool("task", description="查", subagent_type="general-purpose"),
        call_tool("lookup.v1", text="资料"),
        always="不应到达",
    )
    with pytest.raises(AgentWeftError) as caught:
        _invoke(_open_agent(), client, permissions=())
    assert caught.value.code is ErrorCode.FORBIDDEN
    assert len(client.requests) == 2
