"""链路与指标。只依赖 OpenTelemetry 接口，没有配置导出时不产生开销。

导出由 `agentweft.adapters.observability` 配置，使用有界队列在后台发送，后端故障不影响业务。
默认不记录提示词、业务正文、令牌和异常内容，只记录名称、耗时、用量与错误码。
"""

import asyncio
import logging
import time
import traceback
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from enum import StrEnum

from opentelemetry import context, metrics, propagate, trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from pydantic_core import to_json

from agentweft.contracts import AgentWeftError
from agentweft.kernel.errors import Parked

type Attributes = Mapping[str, str | int | float | bool]

# 本模块的日志。
_log = logging.getLogger(__name__)
# 链路与指标的来源名称。
_SCOPE = "agentweft"
# 正在执行的流程节点。没有使用流程时为 `main`。
current_node: ContextVar[str] = ContextVar("agentweft_node", default="main")


# 被观测的操作类型，用作链路名称前缀与指标标签。
class Operation(StrEnum):
    # 处理一个 HTTP 请求。
    REQUEST = "request"
    # 一次短请求。
    INVOKE = "invoke"
    # 长任务的一次执行。等待之后恢复会产生新的一次。
    RUN = "run"
    # 流程中的一个节点，或业务代码标记的一个阶段。
    NODE = "node"
    # 只读工具调用。
    TOOL = "tool"
    # 模型调用。
    MODEL = "model"
    # 登记写入意图。
    PROPOSE = "propose"
    # 执行器提交写入。
    SUBMIT = "submit"
    # 执行器对账。
    RECONCILE = "reconcile"


class Telemetry:
    """统一的观测入口。进程内共享一个。"""

    def __init__(self) -> None:
        """取得全局的链路与指标接口。必须在导出配置完成之后创建。"""
        self._tracer = trace.get_tracer(_SCOPE)
        meter = metrics.get_meter(_SCOPE)
        self._duration = meter.create_histogram(
            "agentweft.operation.duration", unit="s", description="操作耗时，按类型与结果码区分"
        )
        self._tokens = meter.create_counter(
            "agentweft.model.tokens", unit="{token}", description="模型令牌用量"
        )

    @contextmanager
    def span(
        self,
        operation: Operation,
        name: str,
        attributes: Attributes | None = None,
        *,
        nested: bool = True,
        lasted_s: float = 0.0,
    ) -> Iterator[Span]:
        """记录一个操作的链路片段与耗时指标。

        Args:
            operation: 操作类型。
            name: 操作对象的名称，取值数量必须有限，不得包含编号。
            attributes: 只写入链路的附加内容，可以包含编号。
            nested: 期间产生的片段是否归在它之下。跨越异步生成器的 `yield` 时必须为 False。
            lasted_s: 操作已经进行了多久，单位秒，用于补记。

        Yields:
            当前链路片段，可继续补充属性。
        """
        started, outcome = time.perf_counter() - lasted_s, "ok"
        span = self._tracer.start_span(
            f"{operation.value} {name}",
            kind=_KINDS.get(operation, SpanKind.INTERNAL),
            attributes={"agentweft.node": current_node.get(), **(attributes or {})},
            start_time=time.time_ns() - round(lasted_s * 1e9),
        )
        # 不记录异常内容，其中可能包含业务正文。
        scope = trace.use_span(span, record_exception=False, set_status_on_exception=False)
        try:
            with scope if nested else nullcontext():
                yield span
        except BaseException as error:
            outcome = outcome_of(error)
            raise
        finally:
            span.set_attribute("agentweft.outcome", outcome)
            if outcome not in _NORMAL:
                span.set_status(Status(StatusCode.ERROR, outcome))
            span.end()
            self._duration.record(
                time.perf_counter() - started,
                {"operation": operation.value, "name": name, "outcome": outcome},
            )

    @contextmanager
    def node(self, name: str) -> Iterator[Span]:
        """标记正在执行的流程节点，期间的工具与模型调用都归在它之下。

        Args:
            name: 节点名。

        Yields:
            节点的链路片段。
        """
        token = current_node.set(name)
        try:
            with self.span(Operation.NODE, name) as span:
                yield span
        finally:
            current_node.reset(token)

    def count_tokens(
        self, span: Span, model: str, input_tokens: int | None, output_tokens: int | None
    ) -> None:
        """累计模型用量，并写入本次调用的链路片段。

        Args:
            span: 本次调用的链路片段。
            model: 模型名。
            input_tokens: 输入令牌；没有报告为 None，不计入。
            output_tokens: 输出令牌；没有报告为 None，不计入。
        """
        for direction, count in (("input", input_tokens), ("output", output_tokens)):
            if count is not None:
                self._tokens.add(count, {"model": model, "direction": direction})
                span.set_attribute(f"gen_ai.usage.{direction}_tokens", count)


# 不属于进程内部的操作。
_KINDS = {
    Operation.REQUEST: SpanKind.SERVER,
    Operation.TOOL: SpanKind.CLIENT,
    Operation.MODEL: SpanKind.CLIENT,
    Operation.SUBMIT: SpanKind.CLIENT,
    Operation.RECONCILE: SpanKind.CLIENT,
}
# 不算错误的结果码。
_NORMAL = frozenset({"ok", "waiting", "cancelled"})


def outcome_of(error: BaseException) -> str:
    """把异常归为结果码，用于链路状态与指标标签。

    Args:
        error: 异常。

    Returns:
        框架错误使用其错误码；等待与取消单独标记；其余为 `internal`。
    """
    if isinstance(error, AgentWeftError):
        return error.code.value
    if isinstance(error, Parked):
        return "waiting"
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    return "internal"


def as_text(content: object, limit: int) -> str:
    """把正文转换成链路属性使用的文字。内容再特殊也不报错，否则记录正文会影响业务。

    Args:
        content: 文字，或任意对象。
        limit: 最多保留的字符数。

    Returns:
        文字原样返回，其余转换成 JSON；超长时截断并注明原长度。
    """
    if isinstance(content, str):
        # 不完整的表情等字符无法编码，会让整批链路发送失败。
        text = content.encode(errors="replace").decode()
    else:
        try:
            text = to_json(content, bytes_mode="base64", serialize_unknown=True).decode()
        except ValueError:
            text = f"无法转换的 {type(content).__name__}"
    return text if len(text) <= limit else f"{text[:limit]}……（共 {len(text)} 个字符）"


def current_trace_parent() -> str | None:
    """导出当前链路标识，用于写入任务与动作或传给下游。

    Returns:
        W3C traceparent；当前没有链路时为 None。
    """
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier.get("traceparent")


def trace_id(trace_parent: str | None) -> str | None:
    """从链路标识中取出链路编号。

    Args:
        trace_parent: W3C traceparent。

    Returns:
        32 位十六进制编号；没有链路时为 None。
    """
    return trace_parent.split("-")[1] if trace_parent else None


@contextmanager
def continue_trace(headers: Mapping[str, str]) -> Iterator[None]:
    """接上调用方的链路。

    Args:
        headers: 含有 `traceparent` 的键值；缺失时开始新的链路。

    Yields:
        链路生效期间。
    """
    token = context.attach(propagate.extract(headers))
    try:
        yield
    finally:
        context.detach(token)


def log_failure(what: str, error: BaseException) -> None:
    """记录意外错误的类型与调用位置。错误说明可能包含业务正文，只在 DEBUG 级别输出，供本地开发使用。

    Args:
        what: 正在进行的操作。
        error: 错误。
    """
    frames = "".join(traceback.format_tb(error.__traceback__))
    _log.error("%s失败: %s\n%s", what, type(error).__qualname__, frames)
    _log.debug("%s失败的完整原因", what, exc_info=error)
