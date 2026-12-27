"""让第三方 Agent 库使用应用实例绑定的模型。"""

import dataclasses
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    InvalidToolCall,
    ToolCall,
    convert_to_openai_messages,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import PrivateAttr

from agentweft.adapters.governed import Control, govern, requires_tool
from agentweft.adapters.langchain_models import LangChainModel
from agentweft.adapters.langgraph import scope_of
from agentweft.contracts import ModelClient, ModelReply, ModelRequest, ModelRole, Run
from agentweft.kernel.errors import denied


def kernel_model(
    run: Run,
    role: ModelRole,
    harness: str | None = None,
    *,
    allowed: frozenset[str] | None = None,
    narrated: bool = False,
    context_tokens: int | None = None,
) -> BaseChatModel:
    """创建 Agent 使用的模型。调用计入本次执行的预算、并发与用量。

    模型服务是 `LangChainModel` 时，得到的就是原模型类型的实例，内容块、推理、提示词缓存与供应方
    专用工具都原样可用。其他模型服务使用框架的中立契约，只支持文字、工具与图片。

    Args:
        run: 运行接口。
        role: 应用已声明的模型角色。
        harness: Deep Agents 的配置名称，用 `register_harness_profile` 登记；None 表示按模型的供应方
            选择上游自带的配置。
        allowed: 允许模型看到的工具名；None 表示不限制。
        narrated: 是否把回复文字作为任务事件逐段发送。
        context_tokens: 模型的上下文长度，Agent 据此决定何时压缩历史；None 表示使用模型自带的信息。

    Returns:
        LangChain 模型，只支持异步调用。

    Raises:
        AgentWeftError: 应用没有声明这个角色。
    """
    scope = scope_of(run)
    instance = scope.caller.instance
    if role not in instance.application.models:
        raise denied(f"应用没有声明模型角色 {role.name}")
    source, binding = instance.models[role.name]
    template = ModelRequest(
        model=binding.model,
        messages=(),
        max_output_tokens=role.max_output_tokens,
        temperature=role.temperature,
        options=binding.options,
        timeout_s=binding.timeout_s,
    )
    if isinstance(source.client, LangChainModel):
        model = source.client.create(template)
    else:
        model = ContractModel(source.client, template)
    if context_tokens:
        profile = {**(model.profile or {}), "max_input_tokens": context_tokens}
        model = model.model_copy(update={"profile": profile})
    return govern(
        model,
        Control(scope=scope, role=role, harness=harness, allowed=allowed, narrated=narrated),
    )


class ContractModel(BaseChatModel):
    """把框架的模型服务转接成 LangChain 模型，只负责转换格式。"""

    # 模型服务。
    _client: ModelClient = PrivateAttr()
    # 每次调用的共同参数。
    _template: ModelRequest = PrivateAttr()

    def __init__(self, client: ModelClient, template: ModelRequest) -> None:
        """绑定模型服务。

        Args:
            client: 模型服务。
            template: 每次调用的共同参数。
        """
        super().__init__()
        self._client = client
        self._template = template

    @property
    def _llm_type(self) -> str:
        """模型类型标识。"""
        return "agentweft"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        """返回模型标识。

        Args:
            stop: 停止词，未使用。
            kwargs: 其他参数，未使用。

        Returns:
            供应方与模型名称。
        """
        return {
            "ls_provider": self._llm_type,
            "ls_model_name": self._template.model,
            "ls_model_type": "chat",
        }

    def bind_tools(self, tools: Sequence[Any], *, strict: bool | None = None, **kwargs: Any) -> Any:
        """声明本次可用的工具。

        Args:
            tools: 准备交给模型的工具。
            strict: 是否要求模型严格遵守参数格式。
            kwargs: 对话补全接口的其他参数，例如 `tool_choice`。

        Returns:
            已绑定工具的模型。
        """
        definitions = [convert_to_openai_tool(item, strict=strict) for item in tools]
        return self.bind(tools=definitions, **kwargs)

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        """不支持同步调用。

        Args:
            args: 未使用。
            kwargs: 未使用。

        Returns:
            不会返回。

        Raises:
            NotImplementedError: 始终抛出。
        """
        raise NotImplementedError("只支持异步调用")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """调用模型服务。

        Args:
            messages: 对话消息。
            stop: 停止词。
            run_manager: 未使用。
            kwargs: 绑定的工具与其他参数。

        Returns:
            模型回复。
        """
        reply = await self._client.complete(self._request(messages, stop, kwargs))
        message = AIMessage(content=reply.text, **_details(reply))
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """流式调用模型服务。

        Args:
            messages: 对话消息。
            stop: 停止词。
            run_manager: 未使用。
            kwargs: 绑定的工具与其他参数。

        Yields:
            文字片段；最后一段带有工具调用与用量。
        """
        request = self._request(messages, stop, kwargs)
        async with aclosing(self._client.stream(request)) as pieces:
            async for piece in pieces:
                message = AIMessageChunk(content=piece.text, **_details(piece))
                yield ChatGenerationChunk(message=message)

    def _request(
        self, messages: list[BaseMessage], stop: list[str] | None, options: dict[str, Any]
    ) -> ModelRequest:
        """生成框架的模型请求。

        Args:
            messages: 对话消息。
            stop: 停止词。
            options: 绑定的工具与其他参数。

        Returns:
            模型请求，其他参数原样交给模型服务。
        """
        extra = {name: value for name, value in options.items() if value is not None}
        tools, choice = extra.pop("tools", ()), extra.pop("tool_choice", None)
        if isinstance(choice, Mapping):
            extra["tool_choice"] = dict(choice)
        if stop:
            extra["stop"] = stop
        return dataclasses.replace(
            self._template,
            messages=convert_to_openai_messages(messages),
            tools=tools,
            tool_required=requires_tool(choice),
            options={**self._template.options, **extra},
        )


def _details(reply: ModelReply) -> dict[str, Any]:
    """转换文字以外的内容。

    Args:
        reply: 模型服务的回复或片段。

    Returns:
        LangChain 消息的字段，只包含已有的内容。
    """
    valid: list[ToolCall] = []
    invalid: list[InvalidToolCall] = []
    for item in reply.tool_calls:
        arguments = _arguments(item.arguments)
        if isinstance(arguments, dict):
            valid.append(ToolCall(name=item.name, args=arguments, id=item.id))
        else:
            invalid.append(
                InvalidToolCall(
                    type="invalid_tool_call",
                    name=item.name,
                    args=item.arguments,
                    id=item.id,
                    error="参数不是 JSON 对象",
                )
            )
    details: dict[str, Any] = {"tool_calls": valid, "invalid_tool_calls": invalid}
    if reply.input_tokens is not None and reply.output_tokens is not None:
        total = reply.input_tokens + reply.output_tokens
        details["usage_metadata"] = {
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "total_tokens": total,
        }
    if reply.finish_reason:
        details["response_metadata"] = {"finish_reason": reply.finish_reason}
    if reply.reasoning:
        details["additional_kwargs"] = {"reasoning_content": reply.reasoning}
    return details


def _arguments(text: str) -> Any:
    """解析一次工具调用的参数。

    Args:
        text: 模型给出的参数。

    Returns:
        参数；不是合法 JSON 时为 None。
    """
    try:
        return json.loads(text or "{}")
    except ValueError:
        return None
