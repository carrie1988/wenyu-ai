"""把框架产生的链路片段转换成执行步骤，供过程类判分器使用。只在进程内评测时可用。

链路中没有业务正文。工具参数由 `StepRecorder.observe` 在工具实现外层采集，只进入评测证据。
"""

import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from pydantic import BaseModel, JsonValue

from agentweft.contracts import CallContext, ToolHandler
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.telemetry import Operation
from agentweft_eval.trials import Response, Step, Usage

# 转换为步骤的操作类型。
_KINDS = frozenset({Operation.TOOL, Operation.MODEL, Operation.PROPOSE, Operation.NODE})
# 用量属性。
_INPUT, _OUTPUT = "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"


class Recording:
    """一次执行采集到的链路片段。

    Attributes:
        trace_id: 链路编号，32 位十六进制。
        spans: 已结束的片段。
        arguments: 按片段编号索引的工具参数。
    """

    def __init__(self, trace_id: str) -> None:
        """开始采集。

        Args:
            trace_id: 链路编号。
        """
        self.trace_id = trace_id
        self.spans: list[ReadableSpan] = []
        self.arguments: dict[int, JsonValue] = {}

    def steps(self) -> tuple[Step, ...]:
        """列出步骤。

        Returns:
            按开始时间排列的步骤。
        """
        ordered = sorted(self.spans, key=lambda span: span.start_time or 0)
        steps = ((span, _step(span)) for span in ordered)
        return tuple(
            step.model_copy(update={"arguments": self.arguments.get(_span_id(span))})
            for span, step in steps
            if step is not None
        )

    def attach(self, response: Response) -> Response:
        """把步骤补充到响应中。响应已有的用量与链路编号保持不变。

        Args:
            response: 被测系统的响应。

        Returns:
            带有步骤的响应。
        """
        return replace(
            response,
            answer=response.answer.model_copy(update={"steps": self.steps()}),
            usage=self.usage() if response.usage.total is None else response.usage,
            trace_id=response.trace_id or self.trace_id,
        )

    def usage(self) -> Usage:
        """汇总模型用量。任何一次调用没有报告用量时，合计为未知。

        Returns:
            用量；没有调用模型时为 0。
        """
        calls = [span for span in self.spans if span.name.startswith(f"{Operation.MODEL.value} ")]
        return Usage(input_tokens=_total(calls, _INPUT), output_tokens=_total(calls, _OUTPUT))


def _span_id(span: ReadableSpan) -> int:
    """读取片段编号。

    Args:
        span: 链路片段。

    Returns:
        片段编号；没有时为 0。
    """
    return span.context.span_id if span.context else 0


def _total(calls: Sequence[ReadableSpan], attribute: str) -> int | None:
    """合计一项用量。

    Args:
        calls: 模型调用片段。
        attribute: 用量属性名。

    Returns:
        合计；任何一次缺失时为 None。
    """
    total = 0
    for call in calls:
        value = (call.attributes or {}).get(attribute)
        if not isinstance(value, int):
            return None
        total += value
    return total


def _step(span: ReadableSpan) -> Step | None:
    """转换一个片段。

    Args:
        span: 链路片段。

    Returns:
        步骤；不属于需要的操作类型时为 None。
    """
    kind, _, name = span.name.partition(" ")
    if kind not in _KINDS or span.start_time is None or span.end_time is None:
        return None
    return Step(
        kind=kind,
        name=name,
        outcome=str((span.attributes or {}).get("agentweft.outcome", "ok")),
        duration_ms=(span.end_time - span.start_time) / 1e6,
    )


class StepRecorder(SpanProcessor):
    """按链路编号分别采集，并发执行的用例互不混淆。创建后立即接入全局链路。"""

    def __init__(self) -> None:
        """接入全局链路；还没有配置时创建一个不导出的配置。"""
        provider = trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):
            provider = TracerProvider()
            trace.set_tracer_provider(provider)
        provider.add_span_processor(self)
        self._tracer = provider.get_tracer("agentweft_eval")
        self._lock = threading.Lock()
        self._active: dict[str, Recording] = {}

    def observe(self, catalog: Catalog) -> None:
        """采集目录中全部工具收到的参数。只用于评测进程，在创建测试台之前调用一次。

        Args:
            catalog: 被测平台的能力目录，其中的工具实现会被替换为带采集的版本。
        """
        for refs in catalog.handlers.values():
            for ref, handler in refs.items():
                refs[ref] = self._observed(handler)

    def _observed(self, handler: ToolHandler[Any, Any]) -> ToolHandler[Any, Any]:
        """在工具实现外层采集参数。

        Args:
            handler: 工具实现。

        Returns:
            行为相同的实现。
        """

        async def call(ctx: CallContext, data: BaseModel) -> BaseModel:
            """保存参数后执行原来的实现。"""
            span = trace.get_current_span().get_span_context()
            with self._lock:
                recording = self._active.get(trace.format_trace_id(span.trace_id))
                if recording is not None:
                    recording.arguments[span.span_id] = data.model_dump(mode="json")
            result: BaseModel = await handler(ctx, data)
            return result

        return call

    @contextmanager
    def record(self) -> Iterator[Recording]:
        """采集期间产生的片段。

        Yields:
            采集结果，退出后内容不再变化。
        """
        with self._tracer.start_as_current_span("trial", record_exception=False) as root:
            recording = Recording(trace.format_trace_id(root.get_span_context().trace_id))
            with self._lock:
                self._active[recording.trace_id] = recording
            try:
                yield recording
            finally:
                with self._lock:
                    del self._active[recording.trace_id]

    def on_end(self, span: ReadableSpan) -> None:
        """保存一个已结束的片段。由链路库调用，可能来自任意线程。

        Args:
            span: 链路片段。
        """
        if span.context is None:
            return
        with self._lock:
            recording = self._active.get(trace.format_trace_id(span.context.trace_id))
            if recording is not None:
                recording.spans.append(span)
