"""模型的统一调用入口。普通节点与 Agent 共用同一份预算、并发和用量记录。"""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace

from opentelemetry.trace import Span
from pydantic import BaseModel, JsonValue, ValidationError

from agentweft.contracts import (
    AgentWeftError,
    ErrorCode,
    ModelClient,
    ModelReply,
    ModelRequest,
    ModelRole,
    Phase,
)
from agentweft.kernel.catalog import ModelSource
from agentweft.kernel.errors import denied
from agentweft.kernel.instances import Directory
from agentweft.kernel.limits import Gates
from agentweft.kernel.telemetry import Operation, Telemetry, log_failure
from agentweft.kernel.tools import Caller, timed_out

# 结构化输出不符合契约时，最多调用模型的总次数。
_STRUCTURED_ATTEMPTS = 3
# 请模型改正时的说明，后接具体问题。
_CORRECTION = "输出不符合要求的 JSON 格式，请只返回修正后的 JSON。问题如下：\n"

type ChatMessage = Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True, kw_only=True)
class Prompt:
    """一次模型调用的内容。

    Attributes:
        role: 模型角色。
        messages: OpenAI 对话格式的消息。
        output_schema: 期望输出的 JSON Schema；None 表示自由文本。
        tools: 可供模型调用的工具定义。
        tool_required: 是否必须调用工具。
    """

    role: ModelRole
    messages: Sequence[ChatMessage]
    output_schema: Mapping[str, JsonValue] | None = None
    tools: Sequence[Mapping[str, JsonValue]] = ()
    tool_required: bool = False


class ModelCalls:
    """检查预算与并发后调用应用实例绑定的模型。

    Attributes:
        directory: 停用开关。
        gates: 并发上限。
        telemetry: 观测入口。
    """

    def __init__(self, directory: Directory, gates: Gates, telemetry: Telemetry) -> None:
        """绑定依赖。

        Args:
            directory: 停用开关。
            gates: 并发上限。
            telemetry: 观测入口。
        """
        self.directory = directory
        self.gates = gates
        self.telemetry = telemetry

    async def complete(
        self, caller: Caller, prompt: Prompt, client: ModelClient | None = None
    ) -> ModelReply:
        """调用一次模型，等待完整回复。

        Args:
            caller: 调用方。
            prompt: 调用内容。
            client: 实际发起调用的客户端，由适配层给出；None 表示使用实例绑定的模型服务。

        Returns:
            完整回复。

        Raises:
            AgentWeftError: 预算用尽、并发已满或模型失败。
        """
        source, request = self._prepare(caller, prompt)
        observed = self.telemetry.span(
            Operation.MODEL, request.model, _attributes(caller, request, prompt.role)
        )
        with observed as span:
            async with self.gates.enter(f"model:{source.ref}", source.max_concurrency):
                try:
                    async with asyncio.timeout(request.timeout_s):
                        reply = await (client or source.client).complete(request)
                except AgentWeftError:
                    raise
                except Exception as error:
                    raise _normalized(caller, request.model, error) from error
            self._record(caller, request.model, reply, span)
            return reply

    async def stream(
        self, caller: Caller, prompt: Prompt, client: ModelClient | None = None
    ) -> AsyncGenerator[ModelReply]:
        """调用一次模型，逐段返回回复。

        Args:
            caller: 调用方。
            prompt: 调用内容。
            client: 实际发起调用的客户端，由适配层给出；None 表示使用实例绑定的模型服务。

        Yields:
            回复片段；工具调用与用量在最后一段。

        Raises:
            AgentWeftError: 预算用尽、并发已满或模型失败。
        """
        source, request = self._prepare(caller, prompt)
        last: ModelReply | None = None
        text = ""
        # 生成器会把控制权交还调用方，因此链路片段不能设为当前片段。
        observed = self.telemetry.span(
            Operation.MODEL,
            request.model,
            _attributes(caller, request, prompt.role),
            nested=False,
        )
        gate = self.gates.enter(f"model:{source.ref}", source.max_concurrency)
        with observed as span:
            async with gate, aclosing((client or source.client).stream(request)) as pieces:
                while piece := await _next_piece(caller, request, pieces, begun=bool(last)):
                    # 用量在最后一段。先记为“没有报告”，中途失败或调用方提前结束时才不会漏记。
                    caller.meter.unreported_calls += last is None
                    last = piece
                    text += piece.text
                    yield piece
            caller.meter.unreported_calls -= last is not None
            self._record(caller, request.model, replace(last or ModelReply(), text=text), span)

    async def generate[Out: BaseModel](
        self, caller: Caller, prompt: Prompt, output: type[Out]
    ) -> Out:
        """得到结构化结果。不符合契约时把问题告诉模型并重试。

        Args:
            caller: 调用方。
            prompt: 调用内容。
            output: 输出模型。

        Returns:
            通过校验的结果。

        Raises:
            AgentWeftError: 模型失败，或多次输出仍不符合契约。
        """
        messages, problems = list(prompt.messages), ""
        for _ in range(_STRUCTURED_ATTEMPTS):
            reply = await self.complete(
                caller,
                Prompt(
                    role=prompt.role, messages=messages, output_schema=output.model_json_schema()
                ),
            )
            try:
                return output.model_validate_json(_unfenced(reply.text))
            except ValidationError as error:
                problems = _problems(error)
                messages += [
                    {"role": "assistant", "content": reply.text},
                    {"role": "user", "content": f"{_CORRECTION}{problems}"},
                ]
        raise AgentWeftError(
            ErrorCode.UPSTREAM_INVALID,
            f"模型连续 {_STRUCTURED_ATTEMPTS} 次输出不符合 {output.__name__}: {problems}",
            phase=Phase.RESULT,
        )

    def _prepare(self, caller: Caller, prompt: Prompt) -> tuple[ModelSource, ModelRequest]:
        """检查声明与预算，并生成请求。

        Args:
            caller: 调用方。
            prompt: 调用内容。

        Returns:
            模型服务与请求。

        Raises:
            AgentWeftError: 未声明、已停用或预算用尽。
        """
        role = prompt.role
        if role not in caller.instance.application.models:
            raise denied(f"应用没有声明模型角色 {role.name}")
        source, binding = caller.instance.models[role.name]
        self.directory.require_enabled(caller.principal.tenant_id, "model", binding.model)
        caller.meter.require_tokens()
        return source, ModelRequest(
            model=binding.model,
            messages=prompt.messages,
            max_output_tokens=role.max_output_tokens,
            temperature=role.temperature,
            output_schema=prompt.output_schema,
            tools=prompt.tools,
            tool_required=prompt.tool_required,
            options=binding.options,
            timeout_s=min(binding.timeout_s, caller.meter.remaining_s()),
        )

    def _record(self, caller: Caller, model: str, reply: ModelReply, span: Span) -> None:
        """累计用量，并在允许时记录回复内容。

        Args:
            caller: 调用方。
            model: 模型名。
            reply: 完整回复，带有用量。
            span: 本次调用的链路片段。
        """
        caller.meter.count_tokens(reply.input_tokens, reply.output_tokens)
        self.telemetry.count_tokens(span, model, reply.input_tokens, reply.output_tokens)
        # 只要求调用工具时没有文字。
        span.set_attributes(caller.content(output=reply.text or reply.tool_calls))


async def _next_piece(
    caller: Caller, request: ModelRequest, pieces: AsyncIterator[ModelReply], *, begun: bool
) -> ModelReply | None:
    """取得下一段回复。每一段都单独计时，模型停住不动时能及时发现。

    Args:
        caller: 调用方。
        request: 本次请求，时限用于等待每一段。
        pieces: 模型客户端的输出。
        begun: 是否已经收到过内容。

    Returns:
        下一段；已结束为 None。

    Raises:
        AgentWeftError: 超时或模型失败。已经收到过内容时阶段为 `RESULT`，此时不能改用其他模型。
    """
    try:
        async with asyncio.timeout(min(request.timeout_s, caller.meter.remaining_s())):
            return await anext(pieces, None)
    except AgentWeftError as error:
        error.phase = Phase.RESULT if begun else error.phase
        raise
    except Exception as error:
        failure = _normalized(caller, request.model, error)
        failure.phase = Phase.RESULT if begun else failure.phase
        raise failure from error


def _attributes(caller: Caller, request: ModelRequest, role: ModelRole) -> dict[str, str | int]:
    """生成链路属性，遵循 OpenTelemetry 的生成式 AI 语义约定。

    Args:
        caller: 调用方。
        request: 本次请求。
        role: 模型角色。

    Returns:
        链路属性，只有应用实例允许时才含有提示词。
    """
    return {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": request.model,
        "gen_ai.request.max_tokens": request.max_output_tokens,
        "agentweft.model.role": role.name,
        **caller.content(input=request.messages),
    }


def _normalized(caller: Caller, model: str, error: Exception) -> AgentWeftError:
    """把模型客户端的意外错误归一。

    Args:
        caller: 调用方。
        model: 模型名。
        error: 原始错误。

    Returns:
        框架错误。
    """
    if isinstance(error, TimeoutError):
        return timed_out(caller.meter, model)
    log_failure(f"模型 {model}", error)
    return AgentWeftError(ErrorCode.INTERNAL, f"模型 {model} 调用失败", phase=Phase.UPSTREAM)


def _unfenced(text: str) -> str:
    """去掉部分模型在 JSON 外添加的代码块标记。

    Args:
        text: 模型输出。

    Returns:
        JSON 文本。
    """
    body = text.strip()
    if body.startswith("```") and body.endswith("```"):
        return body.removesuffix("```").partition("\n")[2]
    return body


def _problems(error: ValidationError) -> str:
    """列出校验问题。

    Args:
        error: 校验错误。

    Returns:
        字段与原因，不包含模型的错误输出。
    """
    return "; ".join(
        f"{'.'.join(map(str, item['loc'])) or '整体'}: {item['msg']}" for item in error.errors()
    )
