"""`Run` 接口的实现。每次执行新建一个，业务代码只能通过它使用平台能力。"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from pydantic import BaseModel, JsonValue

from agentweft.contracts import (
    Action,
    ActionTicket,
    AgentWeftError,
    Application,
    ErrorCode,
    EventKind,
    Message,
    ModelRole,
    Phase,
    Principal,
    RunEvent,
    RunTicket,
    SkillSnapshot,
    Step,
    Tool,
)
from agentweft.kernel.conversation import Conversation
from agentweft.kernel.errors import MisuseError, denied, disabled, not_found
from agentweft.kernel.models import Prompt
from agentweft.kernel.proposals import propose, read_receipt
from agentweft.kernel.publishing import BUSINESS_KINDS, Publisher
from agentweft.kernel.services import Services
from agentweft.kernel.skills import load_skill
from agentweft.kernel.steps import ObservedStep
from agentweft.kernel.telemetry import Operation, current_trace_parent, trace_id
from agentweft.kernel.tools import Caller
from agentweft.storage.runs import Lease


@dataclass(slots=True)
class Tenure:
    """长任务的一次执行权，以及需要跨执行保存的内核数据。

    Attributes:
        lease: 租约。
        lease_s: 租约时长，单位秒。
        carried: 跨执行保存的数据：`usage` 用量、`skills` 固定的版本、`failures` 连续失败次数。
        valid_until: 租约的有效期，使用事件循环时钟，每次续租后更新。
        flow_started: 本次执行是否已经启动流程。一个任务只能有一个流程。
    """

    lease: Lease
    lease_s: float
    carried: dict[str, Any]
    valid_until: float
    flow_started: bool = False

    def remaining_s(self) -> float:
        """计算租约还有多久失效。

        Returns:
            剩余秒数，已失效为 0。
        """
        return max(0.0, self.valid_until - asyncio.get_running_loop().time())

    def forget_failures(self) -> None:
        """清零失败次数。任务有了新进展，之前的失败不再算作连续。"""
        self.carried.pop("failures", None)


@dataclass(slots=True)
class RunScope:
    """一次执行的全部状态。

    Attributes:
        services: 内核对象。
        caller: 身份、绑定与预算。
        publisher: 事件去向。
        conversation: 会话。
        tenure: 长任务的执行权；短请求为 None。
        pinned_skills: 本次运行固定的 Skill 版本。
    """

    services: Services
    caller: Caller
    publisher: Publisher
    conversation: Conversation
    tenure: Tenure | None = None
    pinned_skills: dict[str, int] = field(default_factory=dict)

    @property
    def principal(self) -> Principal:
        """当前主体。"""
        return self.caller.principal

    @property
    def run_id(self) -> UUID | None:
        """长任务编号；短请求为 None。"""
        return self.caller.run_id

    @property
    def trace_id(self) -> str | None:
        """链路编号；没有链路时为 None。"""
        return trace_id(current_trace_parent())

    def carried(self) -> dict[str, Any]:
        """导出需要跨执行保存的数据。

        Returns:
            内核数据，包含最新用量。
        """
        base = self.tenure.carried if self.tenure else {}
        return {**base, "usage": self.caller.meter.export(), "skills": self.pinned_skills}

    def require_tenure(self, what: str) -> Tenure:
        """确认当前是长任务。

        Args:
            what: 被使用的能力名称。

        Returns:
            执行权。

        Raises:
            AgentWeftError: 当前是短请求。
        """
        if self.tenure is None:
            raise AgentWeftError(
                ErrorCode.UNSUPPORTED, f"短请求不支持{what}，请改用长任务", phase=Phase.ADMISSION
            )
        return self.tenure

    def settings[S: BaseModel](self, model: type[S]) -> S:
        """读取本实例的参数。

        Args:
            model: 应用声明的参数模型。

        Returns:
            已校验的参数。

        Raises:
            MisuseError: 与应用声明的参数模型不一致。
        """
        value = self.caller.instance.settings
        if not isinstance(value, model):
            raise MisuseError(f"应用声明的参数模型不是 {model.__name__}，请在 settings 中声明它")
        return value

    async def call[In: BaseModel, Out: BaseModel](self, tool: Tool[In, Out], data: In) -> Out:
        """调用只读工具。

        Args:
            tool: 应用已声明的工具。
            data: 工具输入。

        Returns:
            按工具契约校验后的结果。
        """
        return await self.services.tools.call(self.caller, tool, data)

    async def generate[Out: BaseModel](
        self, role: ModelRole, messages: Sequence[Message], output: type[Out]
    ) -> Out:
        """调用模型并得到结构化结果。

        Args:
            role: 应用已声明的模型角色。
            messages: 完整消息。
            output: 期望的输出模型。

        Returns:
            通过校验的结果。
        """
        prompt = Prompt(role=role, messages=_chat(messages))
        return await self.services.models.generate(self.caller, prompt, output)

    async def stream(self, role: ModelRole, messages: Sequence[Message]) -> AsyncIterator[str]:
        """调用模型并逐段返回文字。

        Args:
            role: 应用已声明的模型角色。
            messages: 完整消息。

        Yields:
            文字片段。
        """
        prompt = Prompt(role=role, messages=_chat(messages))
        async with contextlib.aclosing(self.services.models.stream(self.caller, prompt)) as pieces:
            async for piece in pieces:
                if piece.text:
                    yield piece.text

    @contextlib.contextmanager
    def step(self, name: str, lasted_s: float = 0.0) -> Iterator[Step]:
        """标记一个业务阶段。只产生链路与指标，不改变工具按节点授权时看到的节点名。

        Args:
            name: 阶段名。
            lasted_s: 已经过去的时长，单位秒。

        Yields:
            正在记录的阶段。
        """
        telemetry = self.services.telemetry
        with telemetry.span(Operation.NODE, name, lasted_s=lasted_s) as span:
            yield ObservedStep(span, self.caller, telemetry)

    async def propose[In: BaseModel, Receipt: BaseModel](
        self, action: Action[In, Receipt], data: In
    ) -> ActionTicket:
        """登记一次写入意图。

        Args:
            action: 应用已声明的写动作。
            data: 参数。

        Returns:
            提案凭证。
        """
        lease = self.require_tenure("写动作").lease
        ticket = await propose(self.services, self.caller, action, data, lease)
        if ticket.created:
            await self.publisher.publish(
                EventKind.ACTION, {"action_id": str(ticket.action_id), "state": ticket.state.value}
            )
        return ticket

    async def receipt[In: BaseModel, Receipt: BaseModel](
        self, action: Action[In, Receipt], ticket: ActionTicket
    ) -> Receipt:
        """读取已成功动作的回执。

        Args:
            action: 提案时使用的写动作。
            ticket: 提案凭证。

        Returns:
            下游回执。
        """
        return await read_receipt(self.services, self.caller, action, ticket)

    async def start[In: BaseModel, Out: BaseModel](
        self, application: Application[In, Out], data: In, request_key: str
    ) -> RunTicket:
        """启动一个长任务。

        Args:
            application: `starts` 中声明过的长任务应用。
            data: 应用输入。
            request_key: 稳定请求键。

        Returns:
            任务凭证。

        Raises:
            AgentWeftError: 没有声明可以启动它。
        """
        target = self.caller.instance.starts.get(application.name)
        if target is None:
            raise denied(f"应用没有声明可以启动 {application.name}")
        return await self.services.admission.accept(
            self.caller.principal, target, data, request_key, self.caller.run_id
        )

    async def follow(self, ticket: RunTicket, timeout_s: float) -> AsyncIterator[RunEvent]:
        """在限定时间内跟随任务事件。

        Args:
            ticket: 任务凭证。
            timeout_s: 最长跟随时间，单位秒；不会超过本次执行的剩余时间。

        Yields:
            任务事件。

        Raises:
            AgentWeftError: 任务不存在，或不是由当前用户启动。
        """
        principal = self.caller.principal
        view = await self.services.views.get(principal.tenant_id, ticket.run_id)
        if view is None or view.subject_id != principal.subject_id:
            raise not_found("任务")
        limit_s = min(timeout_s, self.caller.meter.remaining_s())
        feed = self.services.feed.follow(principal.tenant_id, ticket.run_id, timeout_s=limit_s)
        async with contextlib.aclosing(feed) as events:
            async for event in events:
                if event is not None:
                    yield event

    async def publish(self, kind: EventKind, payload: dict[str, JsonValue]) -> None:
        """向调用方发送进度、文字或产物引用。

        Args:
            kind: 事件类型。
            payload: 事件内容。

        Raises:
            MisuseError: 该类型只能由框架产生。
        """
        if kind not in BUSINESS_KINDS:
            allowed = "、".join(sorted(item.value for item in BUSINESS_KINDS))
            raise MisuseError(f"业务代码不能发送 {kind.value} 事件，可用的类型: {allowed}")
        await self.publisher.publish(kind, payload)

    async def skill(self, ref: str) -> SkillSnapshot:
        """加载本次运行使用的 Skill，并固定其版本。

        Args:
            ref: 名称，或带版本的引用。

        Returns:
            不可变快照。
        """
        if not self.caller.instance.application.skills:
            raise disabled("应用没有启用 Skill")
        snapshot, is_new = await load_skill(self.services, self.caller, ref, self.pinned_skills)
        if is_new and self.tenure:
            # 立即保存，崩溃后恢复时才能继续使用同一版本。
            await self.services.runs.renew(self.tenure.lease, self.tenure.lease_s, self.carried())
        return snapshot

    async def load_session[S: BaseModel](self, model: type[S]) -> S:
        """读取会话状态，并记住版本。

        Args:
            model: 应用声明的会话模型。

        Returns:
            会话状态；新会话返回模型默认值。
        """
        return await self.conversation.load(model)

    async def save_session(self, state: BaseModel) -> None:
        """保存会话状态。

        Args:
            state: 新状态。
        """
        await self.conversation.save(state)


def _chat(messages: Sequence[Message]) -> list[dict[str, JsonValue]]:
    """转换成模型客户端使用的消息格式。

    Args:
        messages: 业务消息。

    Returns:
        OpenAI 对话格式的消息。
    """
    return [{"role": message.role, "content": message.content} for message in messages]
