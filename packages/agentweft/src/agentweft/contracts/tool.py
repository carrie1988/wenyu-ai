"""只读工具契约。普通节点、Agent、MCP 与 Dify 使用同一份声明、校验和授权。"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel

from agentweft.contracts.context import CallContext


# 工具返回值如何交给调用方。
class OutputPolicy(StrEnum):
    # 只返回输出模型声明的字段，默认值。
    PROJECT = "project"
    # 校验已声明字段后原样返回全部字段，仅用于已登记授权依据的透传接口。
    PASSTHROUGH = "passthrough"


@dataclass(frozen=True, slots=True, kw_only=True)
class Tool[In: BaseModel, Out: BaseModel]:
    """一个没有外部副作用的能力。应用声明它，平台在装配时绑定实现。

    Attributes:
        name: 带版本的唯一名称，例如 `data.schema.v1`；不兼容变更使用新版本号。
        permission: 调用者必须具有的平台权限。
        input: 输入模型。
        output: 输出模型。
        timeout_s: 单次调用上限，单位秒；实际时限取它与任务剩余时间的较小值。
        output_policy: 返回值处理方式。
        model_view: 把输出转换成允许模型看到的内容；为 None 时不能交给 Agent。
        max_concurrency: 全部实例合计的并发上限；None 表示由下游自行保护。
        description: 给模型看的用途说明；交给 Agent 的工具必须填写。
    """

    name: str
    permission: str
    input: type[In]
    output: type[Out]
    timeout_s: float
    output_policy: OutputPolicy = OutputPolicy.PROJECT
    model_view: Callable[[Out], BaseModel] | None = None
    max_concurrency: int | None = None
    description: str = ""


class ToolHandler[In: BaseModel, Out: BaseModel](Protocol):
    """工具的实现。由适配层提供，必须能被并发调用。"""

    async def __call__(self, ctx: CallContext, data: In) -> Out:
        """执行一次查询或计算。

        Args:
            ctx: 可信上下文，资源级权限必须按其中的主体判断。
            data: 已通过校验的输入。

        Returns:
            输出模型的实例。返回其他类型时由内核按工具契约校验，不符合则报错。

        Raises:
            AgentWeftError: 上游失败时抛出，需保留上游状态码。
        """
        ...
