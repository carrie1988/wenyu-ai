"""使用 LangChain 的模型类作为模型服务，适用于 OpenAI 兼容协议之外的服务，例如 Anthropic。"""

import json
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx2
from langchain_core.exceptions import ContextOverflowError
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, convert_to_messages
from langchain_core.messages.ai import UsageMetadata
from langchain_core.runnables import Runnable

from agentweft.adapters.http import overflow_error, status_error, transport_error
from agentweft.contracts import (
    AgentWeftError,
    ErrorCode,
    ModelReply,
    ModelRequest,
    Phase,
    ToolCallRequest,
)


class LangChainModel:
    """把 LangChain 的模型类转接成模型服务。结构化输出只在提示词中说明。

    Attributes:
        create: 根据请求创建模型。应设置模型名、输出上限、温度与时限，并关闭自动重试。
    """

    def __init__(self, create: Callable[[ModelRequest], BaseChatModel]) -> None:
        """绑定模型类。

        Args:
            create: 根据请求创建模型。应复用同一个 HTTP 客户端，避免每次重新建立连接。
        """
        self.create = create

    async def complete(self, request: ModelRequest) -> ModelReply:
        """完成一次调用。

        Args:
            request: 调用内容。

        Returns:
            完整回复。

        Raises:
            AgentWeftError: 连接失败、服务报错或返回格式不符。
        """
        with translated():
            message = await self._model(request).ainvoke(_messages(request))
            return _reply(message, message.text)

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelReply]:
        """流式调用。

        Args:
            request: 调用内容。

        Yields:
            文字增量；最后一段带有工具调用与用量。

        Raises:
            AgentWeftError: 连接失败、服务报错或返回格式不符。
        """
        whole: AIMessageChunk | None = None
        with translated():
            async for piece in self._model(request).astream(_messages(request)):
                if not isinstance(piece, AIMessageChunk):
                    raise TypeError("模型没有返回流式片段")
                whole = piece if whole is None else whole + piece
                if piece.text:
                    yield ModelReply(piece.text)
            if whole is None:
                raise ValueError("模型没有返回内容")
            last = _reply(whole, "")
        yield last

    def _model(self, request: ModelRequest) -> Runnable[LanguageModelInput, AIMessage]:
        """创建模型并声明工具。

        Args:
            request: 调用内容。

        Returns:
            可以调用的模型。
        """
        model = self.create(request)
        if not request.tools:
            return model
        choice = "any" if request.tool_required else None
        return model.bind_tools([dict(item) for item in request.tools], tool_choice=choice)


def _messages(request: ModelRequest) -> list[Any]:
    """转换消息，需要结构化输出时附上格式说明。

    Args:
        request: 调用内容。

    Returns:
        LangChain 消息。
    """
    messages: list[Any] = convert_to_messages([dict(item) for item in request.messages])
    if request.output_schema is not None:
        schema = json.dumps(request.output_schema, ensure_ascii=False)
        text = f"只返回符合以下 JSON Schema 的 JSON，不要添加其他文字：\n{schema}"
        messages += convert_to_messages([{"role": "user", "content": text}])
    return messages


def _reply(message: AIMessage, text: str) -> ModelReply:
    """转换完整的回复。无效的工具调用原样交给内核检查。

    Args:
        message: LangChain 的回复。
        text: 回复文字；流式时已逐段返回，因此为空。

    Returns:
        框架的回复；服务没有报告用量时为 None。
    """
    valid = [
        ToolCallRequest(item["id"] or "", item["name"], json.dumps(item["args"]))
        for item in message.tool_calls
    ]
    invalid = [
        ToolCallRequest(item["id"] or "", item["name"] or "", item["args"] or "")
        for item in message.invalid_tool_calls
    ]
    details = message.response_metadata
    return ModelReply(
        text,
        (*valid, *invalid),
        *counted(message.usage_metadata),
        finish_reason=details.get("finish_reason") or details.get("stop_reason"),
        reasoning="".join(
            item.get("reasoning", "")
            for item in message.content_blocks
            if item["type"] == "reasoning"
        ),
    )


def counted(usage: UsageMetadata | None) -> tuple[int | None, int | None]:
    """取出用量。

    Args:
        usage: LangChain 的用量；None 表示服务没有报告。

    Returns:
        输入与输出令牌。
    """
    return (usage["input_tokens"], usage["output_tokens"]) if usage else (None, None)


@contextmanager
def translated() -> Iterator[None]:
    """把各家 SDK 的异常转换成框架错误，说明中不包含服务返回的正文。

    Yields:
        调用期间。

    Raises:
        AgentWeftError: 调用失败。
    """
    try:
        yield
    except AgentWeftError:
        # 由框架的模型服务抛出，已经带有准确的错误码。
        raise
    except ContextOverflowError as error:
        raise overflow_error() from error
    except Exception as error:
        status = getattr(error, "status_code", None)
        if isinstance(status, int):
            headers = getattr(getattr(error, "response", None), "headers", {})
            raise status_error(status, headers.get("retry-after")) from error
        # 各家 SDK 会把连接错误包装成自己的类型，原始错误在 __cause__ 中。
        causes = (error, error.__cause__)
        if any(isinstance(item, TimeoutError | httpx2.TimeoutException) for item in causes):
            raise transport_error(error, timed_out=True) from error
        if any(isinstance(item, OSError | httpx2.HTTPError) for item in causes):
            raise transport_error(error, timed_out=False) from error
        raise AgentWeftError(
            ErrorCode.UPSTREAM_INVALID, "模型调用失败或返回的格式不符合协议", phase=Phase.RESULT
        ) from error
