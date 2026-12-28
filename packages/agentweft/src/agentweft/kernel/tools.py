"""只读工具的统一调用入口。流程节点、Agent 与工具网关都经过这里。"""

import asyncio
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from uuid import UUID

from opentelemetry.trace import Span
from pydantic import BaseModel, ValidationError

from agentweft.contracts import (
    AgentWeftError,
    CallContext,
    ErrorCode,
    Phase,
    Principal,
    Tool,
    ToolHandler,
)
from agentweft.kernel.access import Access
from agentweft.kernel.errors import denied
from agentweft.kernel.instances import Directory, ResolvedInstance
from agentweft.kernel.limits import Gates, Meter
from agentweft.kernel.telemetry import (
    Operation,
    Telemetry,
    as_text,
    current_node,
    current_trace_parent,
    log_failure,
)


@dataclass(frozen=True, slots=True)
class Caller:
    """一次执行的身份、绑定与预算。

    Attributes:
        principal: 当前主体。
        instance: 应用实例。
        meter: 本次执行的预算。
        run_id: 长任务编号；短请求为 None。
    """

    principal: Principal
    instance: ResolvedInstance
    meter: Meter
    run_id: UUID | None = None

    def context(self, limit_s: float) -> CallContext:
        """为一次下游调用创建可信上下文。

        Args:
            limit_s: 本次调用的时限，单位秒。

        Returns:
            调用上下文。
        """
        return CallContext(
            principal=self.principal,
            instance_id=self.instance.instance_id,
            node=current_node.get(),
            run_id=self.run_id,
            trace_parent=current_trace_parent(),
            deadline_monotonic_s=time.monotonic() + limit_s,
        )

    def content(self, **sides: object) -> dict[str, str]:
        """把正文转换成链路属性，名称采用 OpenInference 约定。

        Args:
            sides: `input` 或 `output` 与其内容；None 表示没有。

        Returns:
            链路属性；应用实例没有允许记录正文时为空。
        """
        limit = self.instance.record_content_chars
        known = {side: value for side, value in sides.items() if limit and value is not None}
        return {f"{side}.value": as_text(value, limit) for side, value in known.items()}


class ToolCalls:
    """按固定顺序检查并执行工具：清单、停用、权限、预算、并发、时限、返回值。

    Attributes:
        directory: 应用实例与停用开关。
        access: 权限检查。
        gates: 并发上限。
        telemetry: 观测入口。
    """

    def __init__(
        self, directory: Directory, access: Access, gates: Gates, telemetry: Telemetry
    ) -> None:
        """绑定依赖。

        Args:
            directory: 应用实例与停用开关。
            access: 权限检查。
            gates: 并发上限。
            telemetry: 观测入口。
        """
        self.directory = directory
        self.access = access
        self.gates = gates
        self.telemetry = telemetry

    async def call[In: BaseModel, Out: BaseModel](
        self, caller: Caller, tool: Tool[In, Out], data: In
    ) -> Out:
        """执行一次工具调用。

        Args:
            caller: 调用方。
            tool: 工具声明。
            data: 已校验的输入。

        Returns:
            按输出模型校验后的结果。

        Raises:
            AgentWeftError: 被拒绝、超限或下游失败。
        """
        observed = self.telemetry.span(Operation.TOOL, tool.name, caller.content(input=data))
        with observed as span:
            if tool not in caller.instance.application.tools:
                raise denied(f"应用没有声明工具 {tool.name}")
            self.directory.require_enabled(caller.principal.tenant_id, "tool", tool.name)
            await self.access.require(caller.principal, tool.permission)
            caller.meter.count_call()
            async with self.gates.enter(f"tool:{tool.name}", tool.max_concurrency):
                result = _validated(tool.output, await _run(caller, tool, data))
            span.set_attributes(caller.content(output=result))
            return result

    @contextmanager
    def observed(self, caller: Caller, name: str) -> Iterator[Span]:
        """执行一个没有契约的工具，例如第三方 Agent 自带的工具，只计入预算与观测。

        Args:
            caller: 调用方。
            name: 工具名。

        Yields:
            本次调用的链路片段。

        Raises:
            AgentWeftError: 预算用尽。
        """
        with self.telemetry.span(Operation.TOOL, name) as span:
            caller.meter.count_call()
            yield span


async def _run[In: BaseModel, Out: BaseModel](
    caller: Caller, tool: Tool[In, Out], data: In
) -> object:
    """在时限内执行实现，并把意外错误归一。

    Args:
        caller: 调用方。
        tool: 工具声明。
        data: 输入。

    Returns:
        实现的返回值，尚未校验。

    Raises:
        AgentWeftError: 执行失败。
    """
    limit_s = min(tool.timeout_s, caller.meter.remaining_s())
    handler: ToolHandler[In, Out] = caller.instance.tools[tool.name]
    try:
        async with asyncio.timeout(limit_s):
            return await handler(caller.context(limit_s), data)
    except AgentWeftError:
        raise
    except TimeoutError as error:
        raise timed_out(caller.meter, tool.name) from error
    except Exception as error:
        log_failure(f"工具 {tool.name}", error)
        raise AgentWeftError(
            ErrorCode.INTERNAL, f"工具 {tool.name} 执行失败", phase=Phase.UPSTREAM
        ) from error


def _validated[Out: BaseModel](model: type[Out], result: object) -> Out:
    """按输出模型校验返回值。

    Args:
        model: 输出模型。
        result: 实现的返回值。

    Returns:
        输出模型的实例。

    Raises:
        AgentWeftError: 不符合契约。
    """
    # 只信任恰好是该模型的实例；子类可能带有未声明的字段。
    if type(result) is model:
        return result
    if isinstance(result, BaseModel):
        result = result.model_dump()
    if isinstance(result, Mapping):
        try:
            return model.model_validate(result)
        except ValidationError as error:
            fields = ", ".join(".".join(map(str, item["loc"])) for item in error.errors())
            raise _invalid(f"返回内容不符合契约: {fields}") from None
    raise _invalid("返回内容不是对象")


def _invalid(message: str) -> AgentWeftError:
    """创建返回内容无效的错误。

    Args:
        message: 说明，只包含字段名。

    Returns:
        错误对象。
    """
    return AgentWeftError(ErrorCode.UPSTREAM_INVALID, message, phase=Phase.RESULT)


def timed_out(meter: Meter, what: str) -> AgentWeftError:
    """区分单次调用超时与总时限已到。

    Args:
        meter: 本次执行的预算。
        what: 被调用的对象。

    Returns:
        错误对象。
    """
    if meter.remaining_s() <= 0:
        return AgentWeftError(ErrorCode.DEADLINE_EXCEEDED, "已达到总时限", phase=Phase.UPSTREAM)
    return AgentWeftError(
        ErrorCode.UPSTREAM_TIMEOUT, f"{what} 超时", phase=Phase.UPSTREAM, retryable=True
    )
