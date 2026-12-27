"""收集本进程产生的链路与指标，供测试核对。"""

from collections.abc import Iterator
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentweft.adapters.observability import configure_export


class Observed:
    """与线上相同的导出配置，只是把数据留在内存。每个测试进程只能创建一次。"""

    def __init__(self) -> None:
        """配置全局链路与指标。"""
        self._spans, self._metrics = InMemorySpanExporter(), InMemoryMetricReader()
        configure_export("tests", "1", spans=self._spans, measures=self._metrics)

    def spans(self, trace_id: str) -> list[ReadableSpan]:
        """列出一条链路的全部片段。

        Args:
            trace_id: 链路编号。

        Returns:
            按开始时间排列的片段。
        """
        provider = trace.get_tracer_provider()
        assert isinstance(provider, TracerProvider)
        provider.force_flush()
        found = [
            span
            for span in self._spans.get_finished_spans()
            if span.context and trace.format_trace_id(span.context.trace_id) == trace_id
        ]
        return sorted(found, key=lambda span: span.start_time or 0)

    def points(self, metric: str) -> Iterator[tuple[dict[str, Any], Any]]:
        """读取一个指标的当前取值。

        Args:
            metric: 指标名称。

        Yields:
            标签与数据点。
        """
        data = self._metrics.get_metrics_data()
        for resource in data.resource_metrics if data else ():
            for scope in resource.scope_metrics:
                for item in scope.metrics:
                    if item.name == metric:
                        for point in item.data.data_points:
                            yield dict(point.attributes or {}), point
