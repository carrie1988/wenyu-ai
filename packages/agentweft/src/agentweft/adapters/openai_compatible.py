"""OpenAI 兼容协议的模型客户端，适用于模型网关与自建推理服务。协议细节由官方 SDK 处理。"""

import dataclasses
import json
from collections.abc import AsyncGenerator, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

import httpx2
from langchain_core.exceptions import ContextOverflowError
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
)
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat import ChatCompletion

from agentweft.adapters.http import overflow_error, status_error, transport_error
from agentweft.contracts import (
    AgentWeftError,
    ErrorCode,
    ModelReply,
    ModelRequest,
    Phase,
    ToolCallRequest,
)
from agentweft.kernel.telemetry import current_trace_parent

# 服务用来表示内容过长的错误码。
_OVERFLOW = "context_length_exceeded"
# 结构化输出的实现方式：由服务约束格式，或只在提示词中说明。
type StructuredMode = Literal["json_schema", "json_object", "prompt"]


class OpenAICompatibleModel:
    """调用对话补全接口。不重试，重试由内核与流程决定。

    Attributes:
        client: SDK 客户端。
        structured: 服务支持的结构化输出方式。
    """

    def __init__(self, client: AsyncOpenAI, *, structured: StructuredMode = "json_schema") -> None:
        """绑定服务。

        Args:
            client: SDK 客户端，已配置地址与凭据。
            structured: 服务支持的结构化输出方式。
        """
        self.client = client.with_options(max_retries=0)
        self.structured = structured

    async def complete(self, request: ModelRequest) -> ModelReply:
        """完成一次调用。

        Args:
            request: 调用内容。

        Returns:
            完整回复。

        Raises:
            AgentWeftError: 连接失败、服务报错或返回格式不符。
        """
        with _translated():
            return _reply(await self.client.chat.completions.create(**self._arguments(request)))

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelReply]:
        """流式调用。

        Args:
            request: 调用内容。

        Yields:
            文字增量；最后一段带有工具调用与用量。

        Raises:
            AgentWeftError: 连接失败、服务报错（包括中途报错）或返回格式不符。
        """
        received = ChatCompletionStreamState()
        with _translated():
            chunks = await self.client.chat.completions.create(
                **self._arguments(request), stream=True, stream_options={"include_usage": True}
            )
            async with chunks:
                async for chunk in chunks:
                    received.handle_chunk(chunk)
                    if chunk.choices and (text := chunk.choices[0].delta.content):
                        yield ModelReply(text)
            last = _reply(received.get_final_completion())
        yield dataclasses.replace(last, text="")

    def _arguments(self, request: ModelRequest) -> dict[str, Any]:
        """转换成 SDK 的参数。

        Args:
            request: 调用内容。

        Returns:
            对话补全的参数，不含流式选项。
        """
        trace_parent = current_trace_parent()
        arguments: dict[str, Any] = {
            "model": request.model,
            "messages": list(request.messages),
            "max_tokens": request.max_output_tokens,
            "timeout": request.timeout_s,
            "extra_body": dict(request.options),
            "extra_headers": {"traceparent": trace_parent} if trace_parent else None,
        }
        if request.temperature is not None:
            arguments["temperature"] = request.temperature
        if request.tools:
            arguments["tools"] = list(request.tools)
            arguments["tool_choice"] = "required" if request.tool_required else "auto"
        if request.output_schema is not None:
            arguments |= self._structured(request.output_schema, arguments["messages"])
        return arguments

    def _structured(
        self, schema: Mapping[str, Any], messages: list[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """按服务支持的方式要求结构化输出。

        Args:
            schema: 期望输出的 JSON Schema。
            messages: 原消息。

        Returns:
            需要合并的参数。
        """
        if self.structured == "json_schema":
            wanted = {"name": "output", "schema": schema, "strict": False}
            return {"response_format": {"type": "json_schema", "json_schema": wanted}}
        text = f"只返回符合以下 JSON Schema 的 JSON，不要添加其他文字：\n{json.dumps(schema)}"
        arguments: dict[str, Any] = {"messages": [*messages, {"role": "system", "content": text}]}
        if self.structured == "json_object":
            arguments["response_format"] = {"type": "json_object"}
        return arguments


def _reply(completion: ChatCompletion) -> ModelReply:
    """转换完整的回复。

    Args:
        completion: SDK 解析的回复。

    Returns:
        框架的回复；服务没有报告用量时为 None。
    """
    choice, usage = completion.choices[0], completion.usage
    message = choice.message
    calls = tuple(
        ToolCallRequest(item.id, item.function.name, item.function.arguments)
        for item in message.tool_calls or ()
        if item.type != "custom"
    )
    # 推理内容不在 OpenAI 的协议中，各家服务使用同一个附加字段。
    reasoning = getattr(message, "reasoning_content", None) or ""
    return ModelReply(
        message.content or "",
        calls,
        usage.prompt_tokens if usage else None,
        usage.completion_tokens if usage else None,
        finish_reason=choice.finish_reason,
        reasoning=reasoning,
    )


@contextmanager
def _translated() -> Iterator[None]:
    """把 SDK 的异常转换成框架错误，说明中不包含服务返回的正文。

    Yields:
        调用期间。

    Raises:
        AgentWeftError: 调用失败。
    """
    try:
        yield
    except APIStatusError as error:
        if error.code == _OVERFLOW:
            raise overflow_error() from ContextOverflowError(_OVERFLOW)
        raise status_error(error.status_code, error.response.headers.get("retry-after")) from error
    except (APITimeoutError, httpx2.TimeoutException) as error:
        raise transport_error(error, timed_out=True) from error
    except (APIConnectionError, httpx2.HTTPError) as error:
        raise transport_error(error, timed_out=False) from error
    except APIError as error:
        raise AgentWeftError(
            ErrorCode.UPSTREAM_UNAVAILABLE,
            "模型服务中途报错",
            phase=Phase.UPSTREAM,
            retryable=True,
        ) from error
    except (ValueError, LookupError, TypeError, AttributeError, AssertionError) as error:
        raise AgentWeftError(
            ErrorCode.UPSTREAM_INVALID, "模型服务返回的格式不符合协议", phase=Phase.RESULT
        ) from error
