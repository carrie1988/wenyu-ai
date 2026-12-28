"""配置链路、指标与日志的导出。每个进程启动时调用一次。"""

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime

import langsmith
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import CallbackOptions, Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

from agentweft.adapters.redaction import Redactor
from agentweft.kernel.logcontext import log_fields
from agentweft.kernel.telemetry import current_trace_parent, trace_id

# 链路发送队列的上限。队列满时丢弃新的片段，不阻塞业务。
_QUEUE_SIZE = 4096
# 每次发送的片段数。编码期间占用解释器，批量越大，同时进行的请求停顿越久；
# 使用默认的 512 时，实测透传请求的 P99 多约 2 ms，多线程应用多约 10 ms。
_BATCH_SIZE = 32
# 退出前发送剩余数据的时限，单位秒。必须明显小于容器平台的停机宽限期。
_FINISH_S = 5.0


class JsonFormatter(logging.Formatter):
    """把日志写成单行 JSON，附上任务与链路编号，并遮盖凭据。

    Attributes:
        redact: 遮盖函数。
    """

    def __init__(self, redact: Redactor) -> None:
        """指定遮盖函数。

        Args:
            redact: 遮盖函数。
        """
        super().__init__()
        self.redact = redact

    def format(self, record: logging.LogRecord) -> str:
        """格式化一条日志。

        Args:
            record: 日志记录。

        Returns:
            单行 JSON。
        """
        content: dict[str, object] = {
            "at": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **log_fields(),
        }
        if number := trace_id(current_trace_parent()):
            content["trace_id"] = number
        if record.exc_info:
            content["exception"] = self.formatException(record.exc_info)
        return self.redact(json.dumps(content, ensure_ascii=False))


def configure_logging(secrets: Iterable[str] = (), level: str = "INFO") -> None:
    """把根日志改为单行 JSON，输出到标准错误。

    Args:
        secrets: 需要遮盖的凭据。
        level: 框架日志的最低级别。DEBUG 会输出意外错误的完整说明，其中可能有业务正文，
            不得在线上使用。
    """
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter(Redactor(secrets)))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.getLogger("agentweft").setLevel(level)


def configure_export(
    service: str,
    version: str,
    *,
    sample_ratio: float = 1.0,
    spans: SpanExporter | None = None,
    measures: MetricReader | None = None,
) -> Callable[[], None]:
    """开始记录链路与指标。

    地址与认证使用 OpenTelemetry 的标准环境变量，例如 `OTEL_EXPORTER_OTLP_ENDPOINT`。
    链路与指标分别判断，没有配置地址的一项不发送；链路编号始终生成，供日志关联。
    调用方已经采样的链路始终保留，保证一条链路不会只剩一半。

    Args:
        service: 服务名，按角色区分，例如 `agentweft-worker`。
        version: 发布版本号。
        sample_ratio: 新链路的采样比例，0 到 1。
        spans: 链路去向；None 表示按环境变量发送。
        measures: 指标去向；None 表示按环境变量发送。

    Returns:
        进程退出前调用的函数，用于发送剩余数据。
    """
    # LangChain 自带的上报会把提示词与业务正文发往外部，无论环境变量如何设置都关闭。
    langsmith.configure(enabled=False)
    if spans is None and _has_receiver("TRACES"):
        spans = OTLPSpanExporter()
    if measures is None and _has_receiver("METRICS"):
        measures = PeriodicExportingMetricReader(OTLPMetricExporter())
    resource = Resource.create({"service.name": service, "service.version": version})
    tracing = TracerProvider(
        resource=resource,
        sampler=ParentBased(TraceIdRatioBased(sample_ratio)),
        shutdown_on_exit=False,
    )
    if spans:
        tracing.add_span_processor(
            BatchSpanProcessor(spans, max_queue_size=_QUEUE_SIZE, max_export_batch_size=_BATCH_SIZE)
        )
    metering = MeterProvider(
        resource=resource, metric_readers=[measures] if measures else [], shutdown_on_exit=False
    )
    trace.set_tracer_provider(tracing)
    metrics.set_meter_provider(metering)

    return lambda: _finish(tracing.shutdown, metering.shutdown)


def _has_receiver(signal: str) -> bool:
    """判断一类数据是否配置了接收地址。没有配置时，发送者会使用默认的本机地址并不断失败。

    Args:
        signal: `TRACES` 或 `METRICS`。

    Returns:
        配置了共用地址，或这一类专用的地址。
    """
    names = ("OTEL_EXPORTER_OTLP_ENDPOINT", f"OTEL_EXPORTER_OTLP_{signal}_ENDPOINT")
    return any(os.environ.get(name) for name in names)


def _finish(*jobs: Callable[[], None]) -> None:
    """发送剩余数据。超过时限就放弃，不能因为接收端故障而拖住进程退出。

    Args:
        jobs: 各自的停止函数，同时执行。
    """
    threads = [threading.Thread(target=job, daemon=True) for job in jobs]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + _FINISH_S
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))


class HealthGauges:
    """把数据库中的运行健康快照暴露为指标，例如排队数量与转人工的动作数。

    Attributes:
        latest: 最近一次快照，由执行器周期更新。
    """

    def __init__(self) -> None:
        """注册指标。"""
        self.latest: dict[str, float] = {}
        metrics.get_meter("agentweft").create_observable_gauge(
            "agentweft.health",
            callbacks=[self._observe],
            description="排队、结果不明、转人工与待审批的数量和最长等待时间",
        )

    def _observe(self, options: CallbackOptions) -> Iterable[Observation]:
        """返回最近一次快照。

        Args:
            options: 采集选项，未使用。

        Returns:
            每个指标名一个观测值。
        """
        return [Observation(value, {"name": name}) for name, value in self.latest.items()]
