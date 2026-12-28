"""业务代码在执行期间能使用的全部能力。"""

from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, JsonValue

from agentweft.contracts.action import Action, ActionTicket
from agentweft.contracts.application import Application, ModelRole
from agentweft.contracts.context import Principal
from agentweft.contracts.events import EventKind, RunEvent
from agentweft.contracts.tool import Tool


@dataclass(frozen=True, slots=True)
class Message:
    """发给模型的一条消息。

    Attributes:
        role: 消息角色。
        content: 文本内容；身份、令牌和下游地址不得写入。
    """

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class SkillSnapshot:
    """本次运行固定使用的 Skill 版本。

    Attributes:
        ref: 带版本的引用，例如 `user/brief@3`。
        digest: 文档内容摘要，恢复执行时核对。
        document: 文档正文，按不可信输入处理。
    """

    ref: str
    digest: str
    document: str


@dataclass(frozen=True, slots=True)
class RunTicket:
    """已受理的持久任务。

    Attributes:
        run_id: 任务编号。
        created: 是否由本次调用新建；False 表示相同请求键的任务已存在。
    """

    run_id: UUID
    created: bool


class Step(Protocol):
    """正在记录的业务阶段。名称、耗时与结果码由框架记录，这里补充只有业务代码知道的内容。"""

    def note(self, **facts: str | int | float | bool) -> None:
        """补充数量、版本等事实。始终写入链路，因此不得包含业务正文。

        Args:
            facts: 名称与取值，名称原样用作链路属性。
        """
        ...

    def content(self, *, input: object = None, output: object = None) -> None:
        """补充阶段的输入与输出正文。只有应用实例允许记录正文时才写入。

        Args:
            input: 输入，文字或可以转换成 JSON 的内容；None 表示不记录。
            output: 输出，规则同上。
        """
        ...

    def tokens(self, model: str, input_tokens: int | None, output_tokens: int | None) -> None:
        """上报一次由业务代码自行完成的模型调用，每次调用使用单独的阶段。

        `generate` 与 `stream` 的用量由框架记录，不得重复上报。

        Args:
            model: 模型名。
            input_tokens: 输入令牌；模型服务没有报告时为 None，不得填 0。
            output_tokens: 输出令牌；规则同上。
        """
        ...


class Run(Protocol):
    """单次执行的接口。由内核创建并注入，业务代码不得自行构造或跨执行保存。"""

    @property
    def principal(self) -> Principal:
        """当前主体。只用于展示或审计，不用于自行授权。"""
        ...

    @property
    def run_id(self) -> UUID | None:
        """长任务编号；短请求为 None。"""
        ...

    @property
    def trace_id(self) -> str | None:
        """链路编号，用于写入业务自己的记录，以便从记录找到完整过程。没有链路时为 None。"""
        ...

    def settings[S: BaseModel](self, model: type[S]) -> S:
        """读取本实例的参数，例如默认语言或阈值。

        Args:
            model: 应用声明的参数模型。

        Returns:
            已校验的参数，业务代码不得修改。
        """
        ...

    async def call[In: BaseModel, Out: BaseModel](self, tool: Tool[In, Out], data: In) -> Out:
        """调用只读工具。依次检查白名单、权限、预算和并发，再执行并校验返回值。

        Args:
            tool: 应用已声明的工具。
            data: 工具输入。

        Returns:
            按工具输出策略处理后的结果，与校验结果一致。

        Raises:
            AgentWeftError: 被拒绝、超限或上游失败。
        """
        ...

    async def generate[Out: BaseModel](
        self, role: ModelRole, messages: Sequence[Message], output: type[Out]
    ) -> Out:
        """调用模型并得到结构化结果。

        Args:
            role: 应用已声明的模型角色。
            messages: 完整消息，必须包含本次用户输入。
            output: 期望的输出模型。

        Returns:
            通过校验的结构化结果。

        Raises:
            AgentWeftError: 模型失败，或多次输出仍不符合契约。
        """
        ...

    def stream(self, role: ModelRole, messages: Sequence[Message]) -> AsyncIterator[str]:
        """调用模型并逐段返回文字。需要展示时由业务代码再调用 `publish`。

        Args:
            role: 应用已声明的模型角色。
            messages: 完整消息。

        Returns:
            文字片段的异步迭代器。
        """
        ...

    def step(self, name: str, lasted_s: float = 0.0) -> AbstractContextManager[Step]:
        """标记一个业务阶段，期间的工具与模型调用都归在它之下。可以嵌套，也可以在线程中使用。

        LangGraph 流程的节点由框架自动标记，不需要调用。

        Args:
            name: 阶段名，取值数量必须有限，不得包含编号。
            lasted_s: 已经过去的时长，单位秒，用于补记刚刚结束的阶段。

        Returns:
            上下文管理器，退出时阶段结束。
        """
        ...

    async def propose[In: BaseModel, Receipt: BaseModel](
        self, action: Action[In, Receipt], data: In
    ) -> ActionTicket:
        """登记一次写入意图后立即返回，不会执行写入。

        同一任务内重复调用返回同一个动作，因此流程重放没有副作用。

        Args:
            action: 应用已声明的写动作。
            data: 参数，登记后不可修改。

        Returns:
            提案凭证。

        Raises:
            AgentWeftError: 无权限，或同一业务键已有不同参数的有效动作。
        """
        ...

    async def receipt[In: BaseModel, Receipt: BaseModel](
        self, action: Action[In, Receipt], ticket: ActionTicket
    ) -> Receipt:
        """读取已成功动作的回执。

        Args:
            action: 提案时使用的写动作，用于确定回执类型。
            ticket: 提案凭证。

        Returns:
            下游回执。

        Raises:
            AgentWeftError: 动作尚未成功，或已失败、被拒绝、过期、取消。
        """
        ...

    async def start[In: BaseModel, Out: BaseModel](
        self, application: Application[In, Out], data: In, request_key: str
    ) -> RunTicket:
        """启动一个持久任务，用于把长流程移出当前对话。

        Args:
            application: `starts` 中声明过的持久应用。
            data: 应用输入。
            request_key: 稳定请求键，重复启动返回同一个任务。

        Returns:
            任务凭证。
        """
        ...

    def follow(self, ticket: RunTicket, timeout_s: float) -> AsyncIterator[RunEvent]:
        """在限定时间内跟随任务事件，超时后正常结束，任务继续在后台执行。

        Args:
            ticket: 任务凭证。
            timeout_s: 最长跟随时间，单位秒。

        Returns:
            事件的异步迭代器。
        """
        ...

    async def publish(self, kind: EventKind, payload: dict[str, JsonValue]) -> None:
        """向调用方发送进度、文字或产物引用。

        Args:
            kind: 事件类型，业务代码只能发送进度、文字和产物三类。
            payload: 事件内容。
        """
        ...

    async def skill(self, ref: str) -> SkillSnapshot:
        """加载本次运行使用的 Skill，并固定其版本。

        Args:
            ref: Skill 引用。

        Returns:
            不可变快照。

        Raises:
            AgentWeftError: 未授权、已停用或摘要不一致。
        """
        ...

    async def load_session[S: BaseModel](self, model: type[S]) -> S:
        """读取会话状态，同时记住版本供保存时核对。

        Args:
            model: 应用声明的会话模型。

        Returns:
            会话状态；新会话返回模型默认值。
        """
        ...

    async def save_session(self, state: BaseModel) -> None:
        """保存会话状态。

        Args:
            state: 新状态。

        Raises:
            AgentWeftError: 读取之后已被其他请求修改，错误码为 `conflict`。
        """
        ...
