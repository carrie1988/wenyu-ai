"""平台接入契约。公司已有的身份、权限与模型服务通过实现这些接口接入框架。

监控系统不需要适配：框架直接输出 OpenTelemetry 数据。
"""

from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import JsonValue

from agentweft.contracts.context import Principal


class IdentityProvider(Protocol):
    """把网关凭据转换成可信主体。"""

    async def authenticate(self, headers: Mapping[str, str]) -> Principal:
        """校验请求头中的凭据。

        Args:
            headers: HTTP 请求头，键名为小写。

        Returns:
            可信主体。

        Raises:
            AgentWeftError: 凭据缺失或无效，错误码为 `unauthenticated`。
        """
        ...


class AccessPolicy(Protocol):
    """查询主体当前拥有的平台权限。"""

    async def permissions(self, principal: Principal) -> frozenset[str]:
        """返回主体此刻的全部平台权限，包括其审批角色。

        长任务恢复和写动作提交前都会调用，因此不能依赖用户令牌仍然有效。

        Args:
            principal: 主体。

        Returns:
            权限名集合；主体已停用时返回空集合。
        """
        ...


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    """模型要求调用一个工具。

    Attributes:
        id: 模型给出的调用编号。
        name: 工具名。
        arguments: JSON 文本形式的参数，尚未校验。
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelRequest:
    """一次模型调用。消息与工具使用 OpenAI 对话格式，由客户端转换为实际协议。

    Attributes:
        model: 模型名，来自应用实例的绑定。
        messages: 消息列表。
        max_output_tokens: 输出上限。
        temperature: 采样温度；None 表示不指定。
        output_schema: 期望输出的 JSON Schema；None 表示自由文本。
        tools: 可供模型调用的工具定义。
        tool_required: 是否必须调用至少一个工具；False 表示由模型决定。
        options: 实例绑定与 Agent 给出的附加参数，原样交给客户端。
        timeout_s: 本次调用的时限，单位秒。
    """

    model: str
    messages: Sequence[Mapping[str, JsonValue]]
    max_output_tokens: int
    timeout_s: float
    temperature: float | None = None
    output_schema: Mapping[str, JsonValue] | None = None
    tools: Sequence[Mapping[str, JsonValue]] = ()
    tool_required: bool = False
    options: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ModelReply:
    """模型的完整回复，或流式回复中的一段。

    Attributes:
        text: 文本内容；流式时为增量。
        tool_calls: 要求调用的工具；流式时只在最后一段给出，内容完整。
        input_tokens: 输入令牌；流式时只在最后一段给出。模型服务没有报告时为 None，不得填 0。
        output_tokens: 输出令牌；规则同上。
        finish_reason: 服务给出的停止原因，例如 `length` 表示达到输出上限；流式时在最后一段给出。
        reasoning: 推理内容；流式时在最后一段给出全文。
    """

    text: str = ""
    tool_calls: tuple[ToolCallRequest, ...] = ()
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    reasoning: str = ""


class ModelClient(Protocol):
    """一个模型服务的客户端。必须能被并发调用。"""

    async def complete(self, request: ModelRequest) -> ModelReply:
        """完成一次调用。

        Args:
            request: 调用内容。

        Returns:
            完整回复。

        Raises:
            AgentWeftError: 调用失败，需保留上游状态码。
        """
        ...

    def stream(self, request: ModelRequest) -> AsyncGenerator[ModelReply]:
        """流式调用。

        Args:
            request: 调用内容。

        Returns:
            逐段产生回复的异步生成器，提前关闭时必须释放连接。
        """
        ...
