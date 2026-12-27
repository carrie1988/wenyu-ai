"""应用契约。声明一个业务应用需要的全部能力，平台启动时据此检查绑定是否完整。"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from agentweft.contracts.action import Action
from agentweft.contracts.tool import Tool

if TYPE_CHECKING:
    from agentweft.contracts.run import Run


# 执行方式。
class Mode(StrEnum):
    # 在接收请求的进程内完成，不建任务记录，断线后不能续读。
    INLINE = "inline"
    # 先落库再由 Worker 执行，可等待、可恢复、可续读。
    DURABLE = "durable"


@dataclass(frozen=True, slots=True)
class Budget:
    """单次执行的上限，子 Agent 与父任务共用。它不能代替并发上限。

    Attributes:
        wall_s: 总时长上限，单位秒；持久任务不计等待时间。
        tool_calls: 工具与动作调用总次数。
        model_tokens: 输入与输出令牌合计。
    """

    wall_s: float
    tool_calls: int
    model_tokens: int = 0


@dataclass(frozen=True, slots=True)
class ModelRole:
    """应用对模型的需求。实际模型由应用实例绑定，因此换模型不改代码。

    Attributes:
        name: 角色名，例如 `sql_planner`。
        max_output_tokens: 单次输出上限。
        temperature: 采样温度；None 表示使用绑定模型的默认值。
    """

    name: str
    max_output_tokens: int
    temperature: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Application[In: BaseModel, Out: BaseModel]:
    """一个可独立发布的业务应用。

    同一个应用可以有多个实例，每个实例有自己的租户、模型和下游绑定。

    Attributes:
        name: 唯一名称，例如 `notice.ask`。
        permission: 使用该应用所需的平台权限。
        input: 输入模型。
        output: 输出模型，返回前同样会校验。
        handler: 业务入口，首个参数是运行接口。
        mode: 执行方式。
        budget: 单次执行上限。
        tools: 允许使用的只读工具。
        actions: 允许提交的写动作。
        models: 需要绑定的模型角色。
        settings: 实例参数模型；None 表示没有参数。同一应用的不同实例可以有不同取值。
        session: 会话状态模型；None 表示应用没有会话。
        starts: 允许启动的持久应用名称。
        skills: 是否允许加载用户 Skill。
    """

    name: str
    permission: str
    input: type[In]
    output: type[Out]
    handler: "Callable[[Run, In], Awaitable[Out]]"
    mode: Mode
    budget: Budget
    tools: tuple[Tool[Any, Any], ...] = ()
    actions: tuple[Action[Any, Any], ...] = ()
    models: tuple[ModelRole, ...] = ()
    settings: type[BaseModel] | None = None
    session: type[BaseModel] | None = None
    starts: frozenset[str] = field(default_factory=frozenset)
    skills: bool = False
