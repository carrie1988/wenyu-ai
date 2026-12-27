"""让 LangChain 模型的每次调用都经过内核的预算、并发、记账与链路，同时保留模型自身的全部能力。

做法是为原模型的类型生成一个子类。许多上游功能按模型的类型决定是否启用，例如提示词缓存、延迟加载
工具与供应方专用配置；包装成另一个类型会让它们悄悄失效。
"""

import copy
from collections.abc import AsyncGenerator, AsyncIterator, Iterator, Mapping, Sequence
from contextlib import aclosing, contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Any, NoReturn

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.exceptions import ContextOverflowError
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.chat_models import agenerate_from_stream
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.messages.ai import UsageMetadata, add_usage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import ensure_config
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import JsonValue, PrivateAttr

from agentweft.adapters.langchain_models import counted, translated
from agentweft.contracts import (
    AgentWeftError,
    ErrorCode,
    EventKind,
    ModelReply,
    ModelRequest,
    ModelRole,
    Phase,
)
from agentweft.kernel.errors import MisuseError
from agentweft.kernel.models import Prompt
from agentweft.kernel.scope import RunScope

# 模型给出无效的工具调用时，最多调用模型的总次数。
_ATTEMPTS = 3
# 除字段之外，复制模型时需要一起复制的内部属性。
_PRIVATE = "__pydantic_private__"
# LangChain 为中间件创建的节点，名称以这些结尾。
_MIDDLEWARE_NODES = (".before_agent", ".before_model", ".after_model", ".after_agent")


@dataclass(frozen=True, slots=True, kw_only=True)
class Control:
    """一个模型受到的控制。

    Attributes:
        scope: 运行接口的实现。
        role: 模型角色。
        harness: Deep Agents 的配置名称；None 表示使用模型自己的供应方名称。
        allowed: 允许模型看到的工具名；None 表示不限制。
        narrated: 是否把回复文字作为任务事件逐段发送。
    """

    scope: RunScope
    role: ModelRole
    harness: str | None = None
    allowed: frozenset[str] | None = None
    narrated: bool = False


def govern(model: BaseChatModel, control: Control) -> BaseChatModel:
    """生成受控制的模型。它仍是原类型的实例，字段与连接也与原模型相同。

    Args:
        model: 原模型，不会被修改。
        control: 控制方式。

    Returns:
        受控制的模型，只支持异步调用。
    """
    private = {**(getattr(model, _PRIVATE) or {}), "_control": control}
    governed: BaseChatModel = _as_type(model, _governed_type(type(model)), private)
    return governed


def _runs_in_middleware(metadata: Mapping[str, Any]) -> bool:
    """判断是否由中间件内部的 Agent 执行，例如按完成标准评审的 Agent。

    Args:
        metadata: 运行配置中的 `metadata`。

    Returns:
        外层有中间件的节点时为 True。
    """
    *outer, _ = metadata.get("langgraph_checkpoint_ns", "").split("|")
    return any(name.partition(":")[0].endswith(_MIDDLEWARE_NODES) for name in outer)


def delegate_name(metadata: Mapping[str, Any]) -> str | None:
    """取得正在执行的子 Agent 的名称，用来标注发送给用户的内容。

    Args:
        metadata: 运行配置中的 `metadata`。

    Returns:
        名称；由主 Agent 执行时为 None。
    """
    nested = "|" in metadata.get("langgraph_checkpoint_ns", "")
    return str(metadata.get("lc_agent_name")) if nested else None


def control_of(model: BaseChatModel) -> Control:
    """取得模型受到的控制。

    Args:
        model: 用 `govern` 生成的模型。

    Returns:
        控制方式。

    Raises:
        MisuseError: 模型不受控制，它的调用不会计入预算。
    """
    if not isinstance(model, _Governed):
        raise MisuseError("请用 kernel_model 创建模型，否则调用不会计入预算与用量")
    return model._control


def _as_type(model: BaseChatModel, kind: type[Any], private: dict[str, Any]) -> Any:
    """以另一个类型复制模型。

    Args:
        model: 原模型。
        kind: 新的类型，与原类型的字段相同。
        private: 私有属性。

    Returns:
        副本。
    """
    twin = copy.copy(model)
    object.__setattr__(twin, "__class__", kind)
    object.__setattr__(twin, _PRIVATE, private)
    return twin


@cache
def _governed_type(kind: type[BaseChatModel]) -> type[Any]:
    """为一种模型生成受控制的子类。

    Args:
        kind: 模型类型。

    Returns:
        子类，名称与原类型相同。
    """
    return type(kind.__name__, (_Governed, kind), {"__module__": kind.__module__})


class _Governed(BaseChatModel):
    """加在原模型类型之前的一层，改为由内核发起调用。"""

    # 控制方式。
    _control: Control = PrivateAttr()

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        """返回模型标识，Deep Agents 据此选择配置。

        Args:
            stop: 停止词。
            kwargs: 其他参数。

        Returns:
            供应方与模型名称。
        """
        params: dict[str, Any] = {**super()._get_ls_params(stop=stop, **kwargs)}
        if self._control.harness:
            params["ls_provider"] = self._control.harness
        return params

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        """声明本次可用的工具。限制了工具时，核对没有多出未声明的工具。

        Args:
            tools: 准备交给模型的工具。
            kwargs: 原模型支持的其他参数。

        Returns:
            已绑定工具的模型。

        Raises:
            MisuseError: 出现未声明的工具，通常是上游新增了默认工具。
        """
        allowed = self._control.allowed
        if allowed is not None and (extra := _names(map(convert_to_openai_tool, tools)) - allowed):
            raise MisuseError(f"Agent 出现未声明的工具: {sorted(extra)}")
        return super().bind_tools(tools, **kwargs)

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        """不支持同步调用。

        Args:
            args: 未使用。
            kwargs: 未使用。

        Returns:
            不会返回。
        """
        _refuse_sync()

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        """不支持同步调用。

        Args:
            args: 未使用。
            kwargs: 未使用。

        Returns:
            不会返回。
        """
        _refuse_sync()

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """调用模型。回复中的工具调用无效时，把问题告诉模型并重试。

        Args:
            messages: 对话消息。
            stop: 停止词。
            run_manager: 回调。上游检查到有这个参数才会传入，不能并入 `kwargs`。
            kwargs: 绑定的工具与其他参数。

        Returns:
            模型回复，其中的工具调用全部有效。

        Raises:
            AgentWeftError: 模型失败，或多次给出无效的工具调用。
        """
        dialogue, options = list(messages), {"stop": stop, "run_manager": run_manager, **kwargs}
        for _ in range(_ATTEMPTS):
            exchange = self._exchange(dialogue, options)
            if self._narration(options) is not None and exchange.streams:
                result = await agenerate_from_stream(self._pieces(exchange, options))
            else:
                result = await self._complete(exchange)
            restricted = self._control.allowed is not None
            problem = _problem(result.generations[0].message, kwargs, restricted=restricted)
            if problem is None:
                return result
            # 不回传无效的调用：部分模型服务会因为参数不是 JSON 而拒绝整个请求。
            dialogue.append(HumanMessage(problem))
        raise AgentWeftError(
            ErrorCode.UPSTREAM_INVALID, "模型多次给出无效的工具调用", phase=Phase.UPSTREAM
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """逐段返回回复。已经交给调用方的内容无法收回，因此不检查工具调用，由 Agent 处理。

        Args:
            messages: 对话消息。
            stop: 停止词。
            run_manager: 回调。
            kwargs: 绑定的工具与其他参数。

        Yields:
            原模型给出的片段；原模型不支持流式时只有一段。
        """
        options = {"stop": stop, "run_manager": run_manager, **kwargs}
        exchange = self._exchange(messages, options)
        if exchange.streams:
            async for chunk in self._pieces(exchange, options):
                yield chunk
            return
        message = (await self._complete(exchange)).generations[0].message
        yield ChatGenerationChunk(message=AIMessageChunk(**message.model_dump(exclude={"type"})))

    def _narration(self, options: Mapping[str, Any]) -> dict[str, JsonValue] | None:
        """判断是否把本次回复展示给用户，以及怎样标注。

        Args:
            options: 调用参数。

        Returns:
            随文字一起发送的内容，子 Agent 的回复带有它的名称 `agent`；不展示时为 None。压缩历史、
            审查与评审等内部调用都不展示：它们没有工具，带有 `lc_source` 标记，或由中间件发起。
        """
        manager = options.get("run_manager")
        about = {**ensure_config()["metadata"], **(manager.metadata if manager else {})}
        if not (self._control.narrated and options.get("tools")):
            return None
        if "lc_source" in about or _runs_in_middleware(about):
            return None
        name = delegate_name(about)
        return {"agent": name} if name else {}

    def _exchange(self, messages: list[BaseMessage], options: Mapping[str, Any]) -> _Exchange:
        """准备一次调用，使用当前字段而不是创建时的字段。

        Args:
            messages: 对话消息。
            options: 停止词、回调与其他参数。

        Returns:
            尚未开始的调用。
        """
        _, original = type(self).__bases__
        private = {k: v for k, v in getattr(self, _PRIVATE).items() if k != "_control"}
        return _Exchange(_as_type(self, original, private), messages, options)

    async def _complete(self, exchange: _Exchange) -> ChatResult:
        """经过内核完成一次调用。

        Args:
            exchange: 本次调用。

        Returns:
            模型回复。
        """
        control = self._control
        models, prompt = control.scope.services.models, Prompt(role=control.role, messages=())
        with _overflow_kept():
            await models.complete(control.scope.caller, prompt, exchange)
        return exchange.result

    async def _pieces(
        self, exchange: _Exchange, options: Mapping[str, Any]
    ) -> AsyncGenerator[ChatGenerationChunk]:
        """经过内核流式调用一次，需要时把文字发送给用户。

        Args:
            exchange: 本次调用。
            options: 调用参数。

        Yields:
            原模型给出的片段。
        """
        control, narration = self._control, self._narration(options)
        models, prompt = control.scope.services.models, Prompt(role=control.role, messages=())
        with _overflow_kept():
            async with aclosing(models.stream(control.scope.caller, prompt, exchange)) as pieces:
                async for piece in pieces:
                    if narration is not None and piece.text:
                        shown = narration | {"text": piece.text}
                        await control.scope.publish(EventKind.TEXT_DELTA, shown)
                    if exchange.chunk:
                        yield exchange.chunk


class _Exchange:
    """一次 LangChain 模型调用。以模型服务的形式交给内核，原始结果保存在本对象中。

    Attributes:
        model: 未受控制的模型。
        result: 完整回复，`complete` 成功后才有。
        chunk: 最近的片段。
        streams: 模型是否支持流式。
    """

    def __init__(
        self,
        model: BaseChatModel,
        messages: list[BaseMessage],
        options: Mapping[str, Any],
    ) -> None:
        """记录调用内容。

        Args:
            model: 未受控制的模型。
            messages: 对话消息。
            options: 停止词、回调与其他参数。
        """
        self.model = model
        self.result: ChatResult
        self.chunk: ChatGenerationChunk | None = None
        self.streams = (
            type(model)._astream is not BaseChatModel._astream
            or type(model)._stream is not BaseChatModel._stream
        )
        self._messages, self._options = messages, options

    async def complete(self, request: ModelRequest) -> ModelReply:
        """调用模型，等待完整回复。

        Args:
            request: 未使用，内容在创建时给出。

        Returns:
            文字与用量，供内核记账。
        """
        with translated():
            self.result = await self.model._agenerate(self._messages, **self._options)
        message = self.result.generations[0].message
        return ModelReply(message.text, (), *counted(getattr(message, "usage_metadata", None)))

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelReply]:
        """流式调用模型。

        Args:
            request: 未使用，内容在创建时给出。

        Yields:
            文字，以及到目前为止的用量。
        """
        usage: UsageMetadata | None = None
        with translated():
            async for chunk in self.model._astream(self._messages, **self._options):
                self.chunk = chunk
                if isinstance(chunk.message, AIMessageChunk) and chunk.message.usage_metadata:
                    usage = add_usage(usage, chunk.message.usage_metadata)
                yield ModelReply(chunk.message.text, (), *counted(usage))


@contextmanager
def _overflow_kept() -> Iterator[None]:
    """内容过长时抛出原始错误，Deep Agents 据此压缩历史后重试。

    Yields:
        调用期间。

    Raises:
        ContextOverflowError: 内容超出模型的上下文长度。
    """
    try:
        yield
    except AgentWeftError as error:
        if isinstance(error.__cause__, ContextOverflowError):
            raise error.__cause__ from None
        raise


def _refuse_sync() -> NoReturn:
    """拒绝同步调用，它会绕过内核的控制。

    Returns:
        不会返回。

    Raises:
        NotImplementedError: 始终抛出。
    """
    raise NotImplementedError("只支持异步调用")


def _names(tools: Iterator[Mapping[str, Any]] | Sequence[Mapping[str, Any]]) -> frozenset[str]:
    """列出工具名。

    Args:
        tools: 任意供应方格式的工具定义。

    Returns:
        工具名集合。
    """
    named = (item.get("function", item).get("name") for item in tools)
    return frozenset(name for name in named if name)


def requires_tool(choice: Any) -> bool:
    """判断是否要求模型必须调用工具。

    Args:
        choice: 任意供应方格式的 `tool_choice`。

    Returns:
        是否必须调用。
    """
    kind = choice.get("type") if isinstance(choice, Mapping) else choice
    return kind not in (None, False, "auto", "none")


def _problem(message: BaseMessage, options: Mapping[str, Any], *, restricted: bool) -> str | None:
    """检查回复中的工具调用。

    Args:
        message: 模型回复。
        options: 调用参数，含可用的工具。
        restricted: 是否只允许使用声明的工具，此时在执行之前拦截其他工具，不依赖上游的处理方式。
            没有限制时不检查名称：上游可能有意不把全部工具告诉模型，例如按需搜索的 MCP 工具。

    Returns:
        给模型看的改正说明；没有问题时为 None。
    """
    names = _names(options.get("tools") or ())
    if not names or not isinstance(message, AIMessage):
        return None
    known = f"可用的工具：{', '.join(sorted(names))}"
    if not message.tool_calls and not message.invalid_tool_calls:
        if requires_tool(options.get("tool_choice")):
            return f"必须通过调用工具来继续或给出结论，{known}"
        return None
    for call in (*message.tool_calls, *message.invalid_tool_calls):
        if restricted and call["name"] not in names:
            return f"没有名为 {call['name']} 的工具，{known}"
    for broken in message.invalid_tool_calls:
        return f"调用 {broken['name']} 时给出的参数不是 JSON 对象，请重新调用"
    return None
