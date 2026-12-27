"""让第三方 Agent 库使用内核的模型调用。"""

import dataclasses
import json
from collections.abc import Mapping, Sequence
from contextlib import aclosing
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolCall, convert_to_openai_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field, InstanceOf

from agentweft.adapters.langgraph import scope_of
from agentweft.contracts import (
    AgentWeftError,
    ErrorCode,
    EventKind,
    ModelReply,
    ModelRole,
    Phase,
    Run,
    ToolCallRequest,
)
from agentweft.kernel.errors import MisuseError
from agentweft.kernel.models import Prompt
from agentweft.kernel.scope import RunScope

# 模型给出无效的工具调用时，最多调用模型的总次数。
_REPLY_ATTEMPTS = 3


def kernel_model(
    run: Run,
    role: ModelRole,
    harness: str,
    *,
    allowed: frozenset[str] | None = None,
    narrated: bool = False,
    context_tokens: int | None = None,
) -> "KernelChatModel":
    """创建 Agent 使用的模型。调用计入本次执行的预算、并发与用量。

    Args:
        run: 运行接口。
        role: 应用已声明的模型角色。
        harness: Deep Agents 的配置名称，用 `register_harness_profile` 登记。
        allowed: 允许模型看到的工具名；None 表示不限制。
        narrated: 是否把回复文字作为任务事件逐段发送。
        context_tokens: 模型的上下文长度，Agent 据此决定何时压缩历史。

    Returns:
        LangChain 模型。
    """
    return KernelChatModel(
        scope=scope_of(run),
        role=role,
        harness=harness,
        allowed=allowed,
        narrated=narrated,
        profile={"max_input_tokens": context_tokens} if context_tokens else None,
    )


class KernelChatModel(BaseChatModel):
    """把 LangChain 的模型接口转接到内核，使 Agent 与普通节点共用预算、并发和用量记录。

    Attributes:
        scope: 运行接口的实现。
        role: 模型角色。
        harness: Deep Agents 的配置名称。
        allowed: 允许模型看到的工具名；None 表示不限制。
        narrated: 是否把回复文字作为任务事件逐段发送。
    """

    # 允许保存非 pydantic 类型。
    model_config = ConfigDict(arbitrary_types_allowed=True)
    scope: InstanceOf[RunScope] = Field(exclude=True)
    role: InstanceOf[ModelRole]
    harness: str
    allowed: frozenset[str] | None = None
    narrated: bool = False

    @property
    def _llm_type(self) -> str:
        """模型类型标识。"""
        return self.harness

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        """返回模型标识，Deep Agents 据此选择配置。

        Args:
            stop: 停止词，未使用。
            kwargs: 其他参数，未使用。

        Returns:
            供应方与模型名称。
        """
        return {
            "ls_provider": self.harness,
            "ls_model_name": self.role.name,
            "ls_model_type": "chat",
        }

    def bind_tools(
        self, tools: Sequence[Any], *, tool_choice: str | None = None, **kwargs: Any
    ) -> Any:
        """声明本次可用的工具。限制了工具时，核对没有多出未声明的工具。

        Args:
            tools: 准备交给模型的工具。
            tool_choice: 是否必须调用工具。
            kwargs: 其他参数，忽略。

        Returns:
            已绑定工具的模型。

        Raises:
            MisuseError: 出现未声明的工具，通常是上游新增了默认工具。
        """
        definitions = [convert_to_openai_tool(item) for item in tools]
        if self.allowed is not None and (extra := _names(definitions) - self.allowed):
            raise MisuseError(f"Agent 出现未声明的工具: {sorted(extra)}")
        return self.bind(tools=definitions, tool_required=tool_choice in ("any", "required"))

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        """不支持同步调用。

        Args:
            messages: 未使用。
            args: 未使用。
            kwargs: 未使用。

        Returns:
            不会返回。

        Raises:
            NotImplementedError: 始终抛出。
        """
        raise NotImplementedError("只支持异步调用")

    async def _agenerate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        """调用内核。回复中的工具调用无效时，把问题告诉模型并重试。

        Args:
            messages: 对话消息。
            args: 停止词与回调，未使用。
            kwargs: 由 `bind_tools` 绑定的工具。

        Returns:
            模型回复，其中的工具调用全部有效。

        Raises:
            AgentWeftError: 模型失败，或多次给出无效的工具调用。
        """
        dialogue: list[Any] = [*convert_to_openai_messages(messages)]
        tools, required = kwargs.get("tools", ()), kwargs.get("tool_required", False)
        for _ in range(_REPLY_ATTEMPTS):
            reply = await self._reply(
                Prompt(role=self.role, messages=dialogue, tools=tools, tool_required=required)
            )
            problem = _problem(reply, _names(tools), required)
            if problem is None:
                return ChatResult(generations=[ChatGeneration(message=_message(reply))])
            # 不回传无效的调用：部分模型服务会因为参数不是 JSON 而拒绝整个请求。
            dialogue.append({"role": "user", "content": problem})
        raise AgentWeftError(
            ErrorCode.UPSTREAM_INVALID, "模型多次给出无效的工具调用", phase=Phase.UPSTREAM
        )

    async def _reply(self, prompt: Prompt) -> ModelReply:
        """调用一次模型，需要时逐段发送文字。

        Args:
            prompt: 调用内容。

        Returns:
            完整回复。
        """
        models, caller = self.scope.services.models, self.scope.caller
        # 没有工具的调用来自框架内部，例如压缩历史，不展示给用户。
        if not self.narrated or not prompt.tools:
            return await models.complete(caller, prompt)
        text, last = "", ModelReply()
        async with aclosing(models.stream(caller, prompt)) as pieces:
            async for piece in pieces:
                last = piece
                if piece.text:
                    text += piece.text
                    await self.scope.publish(EventKind.TEXT_DELTA, {"text": piece.text})
        return dataclasses.replace(last, text=text)


def _names(tools: Sequence[Mapping[str, Any]]) -> frozenset[str]:
    """列出工具名。

    Args:
        tools: OpenAI 格式的工具定义。

    Returns:
        工具名集合。
    """
    return frozenset(item["function"]["name"] for item in tools)


def _problem(reply: ModelReply, allowed: frozenset[str], required: bool) -> str | None:
    """检查回复中的工具调用。在执行之前拦截，不依赖上游对未知工具的处理方式。

    Args:
        reply: 模型回复。
        allowed: 允许调用的工具名。
        required: 是否必须调用工具。

    Returns:
        给模型看的改正说明；没有问题时为 None。
    """
    if required and not reply.tool_calls:
        return f"必须通过调用工具来继续或给出结论，可用的工具：{', '.join(sorted(allowed))}"
    for item in reply.tool_calls:
        if item.name not in allowed:
            return f"没有名为 {item.name} 的工具，可用的工具：{', '.join(sorted(allowed))}"
        if not isinstance(_arguments(item), dict):
            return f"调用 {item.name} 时给出的参数不是 JSON 对象，请重新调用"
    return None


def _arguments(call: ToolCallRequest) -> Any:
    """解析一次工具调用的参数。

    Args:
        call: 模型给出的调用。

    Returns:
        参数；不是合法 JSON 时为 None。
    """
    try:
        return json.loads(call.arguments or "{}")
    except ValueError:
        return None


def _message(reply: ModelReply) -> AIMessage:
    """转换模型回复。

    Args:
        reply: 已通过检查的回复。

    Returns:
        LangChain 消息。
    """
    calls = [
        ToolCall(name=item.name, args=_arguments(item), id=item.id) for item in reply.tool_calls
    ]
    return AIMessage(content=reply.text, tool_calls=calls)
