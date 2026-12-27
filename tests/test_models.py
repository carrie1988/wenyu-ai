"""模型适配：两种协议的回复、流式工具调用与错误，都转换成相同的结果。"""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from typing import Any

import httpx2
import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolCallChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from openai import AsyncOpenAI

from agentweft.adapters.langchain_models import LangChainModel
from agentweft.adapters.openai_compatible import OpenAICompatibleModel
from agentweft.contracts import (
    AgentWeftError,
    ErrorCode,
    ModelClient,
    ModelReply,
    ModelRequest,
    Phase,
    ToolCallRequest,
)

# 一个工具的定义。
TOOL = {"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}
# 带有一次工具调用历史的请求。
REQUEST = ModelRequest(
    model="m",
    messages=[
        {"role": "system", "content": "规则"},
        {"role": "user", "content": "算一下"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "add", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "3"},
    ],
    tools=[TOOL],  # type: ignore[list-item]
    max_output_tokens=100,
    timeout_s=5,
)


def _openai(respond: Callable[[httpx2.Request], httpx2.Response]) -> OpenAICompatibleModel:
    """创建访问模拟服务的客户端。

    Args:
        respond: 生成响应的函数。

    Returns:
        模型客户端。
    """
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    return OpenAICompatibleModel(AsyncOpenAI(base_url="http://m/v1", api_key="x", http_client=http))


def _events(*deltas: dict[str, Any], usage: bool = True) -> bytes:
    """生成 OpenAI 协议的流式响应。

    Args:
        deltas: 每段的增量内容。
        usage: 是否在最后报告用量。

    Returns:
        响应正文。
    """
    chunk = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    choices: list[dict[str, Any]] = [
        {"choices": [{"index": 0, "delta": item, "finish_reason": None}]} for item in deltas
    ]
    if usage:
        counted = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
        choices.append({"choices": [], "usage": counted})
    lines = [f"data: {json.dumps(chunk | item)}\n\n" for item in choices]
    return "".join([*lines, "data: [DONE]\n\n"]).encode()


def _call_delta(index: int, arguments: str, **first: str) -> dict[str, Any]:
    """生成工具调用的一段增量。

    Args:
        index: 第几个调用。
        arguments: 参数文本的一部分。
        first: 首段才有的编号与名称。

    Returns:
        增量内容。
    """
    name = {"name": first["name"]} if first else {}
    identity = {"id": first["id"]} if first else {}
    call = {"index": index, **identity, "function": {**name, "arguments": arguments}}
    return {"tool_calls": [call]}


async def _collect(model: ModelClient, request: ModelRequest = REQUEST) -> list[ModelReply]:
    """读完一次流式回复。

    Args:
        model: 模型客户端。
        request: 请求。

    Returns:
        全部片段。
    """
    return [piece async for piece in model.stream(request)]


def test_streamed_tool_calls_arrive_complete_in_the_last_piece() -> None:
    """文字逐段返回；分散在多段中的工具调用拼接完整后，与用量一起在最后给出。"""
    body = _events(
        {"role": "assistant", "content": "先"},
        {"content": "算"},
        {
            "tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "add", "arguments": '{"a"'}}
            ]
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]},
        {"tool_calls": [{"index": 1, "id": "c2", "function": {"name": "add", "arguments": "{}"}}]},
    )
    headers = {"content-type": "text/event-stream"}
    model = _openai(lambda _: httpx2.Response(200, headers=headers, content=body))
    pieces = asyncio.run(_collect(model))
    assert [item.text for item in pieces] == ["先", "算", ""]
    calls = (ToolCallRequest("c1", "add", '{"a": 1}'), ToolCallRequest("c2", "add", "{}"))
    assert pieces[-1] == ModelReply("", calls, 7, 3)


def test_stream_without_usage_is_reported_as_unknown() -> None:
    """服务没有报告用量时为 None，不当作 0。"""
    body = _events({"content": "好"}, usage=False)
    headers = {"content-type": "text/event-stream"}
    model = _openai(lambda _: httpx2.Response(200, headers=headers, content=body))
    assert asyncio.run(_collect(model))[-1].input_tokens is None


class _Interrupted(httpx2.AsyncByteStream):
    """发送一段内容后中断的响应。"""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        """产生内容。

        Yields:
            一段完整的事件。

        Raises:
            ReadError: 模拟连接中断。
        """
        yield _events({"content": "好"}, usage=False).partition(b"data: [DONE]")[0]
        raise httpx2.ReadError("中断")


@pytest.mark.parametrize(
    ("response", "code", "retryable"),
    [
        (lambda _: httpx2.Response(429, headers={"retry-after": "7"}), "upstream_throttled", True),
        (lambda _: httpx2.Response(400, json={}), "upstream_rejected", False),
        (lambda _: httpx2.Response(200, stream=_Interrupted()), "upstream_unavailable", True),
        (
            lambda _: httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"error": {"message": "SECRET"}}\n\n',
            ),
            "upstream_unavailable",
            True,
        ),
    ],
)
def test_stream_failures_are_classified_without_leaking_text(
    response: Any, code: str, retryable: bool
) -> None:
    """限流、拒绝、中途断开与中途报错都有明确的错误码，说明中不含服务返回的正文。"""
    with pytest.raises(AgentWeftError) as caught:
        asyncio.run(_collect(_openai(response)))
    assert (caught.value.code, caught.value.retryable) == (code, retryable)
    assert "SECRET" not in str(caught.value)


class _Service(BaseChatModel):
    """模拟另一种协议的 LangChain 模型。

    Attributes:
        chunks: 依次返回的片段。
        failure: 要抛出的错误。
        seen: 收到的消息与参数。
    """

    chunks: list[AIMessageChunk] = []  # noqa: RUF012 - pydantic 会为每个对象复制
    failure: Any = None
    seen: list[Any] = []  # noqa: RUF012 - 同上

    @property
    def _llm_type(self) -> str:
        """模型类型标识。"""
        return "service"

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        """记录工具。

        Args:
            tools: 工具。
            tool_choice: 是否必须调用工具。
            kwargs: 其他参数。

        Returns:
            绑定后的模型。
        """
        return self.bind(tools=tools, tool_choice=tool_choice)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """返回合并后的全部片段。

        Args:
            messages: 消息。
            stop: 未使用。
            run_manager: 未使用。
            kwargs: 绑定的工具。

        Returns:
            回复。
        """
        whole = _joined(self.chunks)
        self.seen.append((messages, kwargs))
        if self.failure:
            raise self.failure
        message = AIMessage(
            content=whole.content,
            tool_calls=whole.tool_calls,
            invalid_tool_calls=whole.invalid_tool_calls,
            usage_metadata=whole.usage_metadata,
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """逐段返回。

        Args:
            messages: 消息。
            stop: 未使用。
            run_manager: 未使用。
            kwargs: 绑定的工具。

        Yields:
            片段。
        """
        self.seen.append((messages, kwargs))
        if self.failure:
            raise self.failure
        for item in self.chunks:
            yield ChatGenerationChunk(message=item)


def _joined(chunks: Iterable[AIMessageChunk]) -> AIMessageChunk:
    """合并片段。

    Args:
        chunks: 片段。

    Returns:
        完整内容。
    """
    items: Iterator[AIMessageChunk] = iter(chunks)
    whole = next(items, AIMessageChunk(content=""))
    for item in items:
        whole = whole + item
    return whole


def test_langchain_models_give_the_same_reply_shape() -> None:
    """文字、有效与无效的工具调用、用量都能转换；流式与非流式一致。"""

    def part(name: str | None, args: str, call: str | None, index: int) -> ToolCallChunk:
        """生成工具调用的一段。"""
        return ToolCallChunk(name=name, args=args, id=call, index=index)

    service = _Service(
        chunks=[
            AIMessageChunk(content="先算"),
            AIMessageChunk(content="", tool_call_chunks=[part("add", '{"a": ', "c1", 0)]),
            AIMessageChunk(content="", tool_call_chunks=[part(None, "1}", None, 0)]),
            AIMessageChunk(
                content="",
                tool_call_chunks=[part("add", "[1", "c2", 1)],
                usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
            ),
        ]
    )
    model = LangChainModel(lambda _: service)
    pieces = asyncio.run(_collect(model))
    whole = asyncio.run(model.complete(REQUEST))
    assert [item.text for item in pieces] == ["先算", ""]
    assert whole.text == "先算"
    for reply in (pieces[-1], whole):
        assert reply.tool_calls[0] == ToolCallRequest("c1", "add", '{"a": 1}')
        assert (reply.input_tokens, reply.output_tokens) == (7, 3)
    messages, bound = service.seen[0]
    assert [item.type for item in messages] == ["system", "human", "ai", "tool"]
    assert messages[2].tool_calls[0]["name"] == "add"
    assert bound["tools"][0]["function"]["name"] == "add"


class _StatusError(Exception):
    """带有状态码的 SDK 错误。

    Attributes:
        status_code: 状态码。
    """

    status_code = 429


@pytest.mark.parametrize(
    ("failure", "cause", "code"),
    [
        (_StatusError("SECRET"), None, ErrorCode.UPSTREAM_THROTTLED),
        (RuntimeError("SECRET"), httpx2.ReadTimeout("x"), ErrorCode.UPSTREAM_TIMEOUT),
        (RuntimeError("SECRET"), httpx2.ConnectError("x"), ErrorCode.UPSTREAM_UNAVAILABLE),
        (KeyError("SECRET"), None, ErrorCode.UPSTREAM_INVALID),
    ],
)
def test_langchain_failures_are_classified(
    failure: Exception, cause: Exception | None, code: ErrorCode
) -> None:
    """各家 SDK 的错误按状态码与原始原因归类，说明中不含服务返回的正文。"""
    failure.__cause__ = cause
    model = LangChainModel(lambda _: _Service(failure=failure))
    for call in (_collect(model), model.complete(REQUEST)):
        with pytest.raises(AgentWeftError) as caught:
            asyncio.run(call)
        assert caught.value.code is code
        assert "SECRET" not in str(caught.value)
        assert caught.value.phase in (Phase.UPSTREAM, Phase.RESULT)
