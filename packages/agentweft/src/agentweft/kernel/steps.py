"""业务阶段的记录。业务代码只看到 `Step` 契约，不接触链路实现。"""

from dataclasses import dataclass

from opentelemetry.trace import Span

from agentweft.kernel.telemetry import Telemetry
from agentweft.kernel.tools import Caller


@dataclass(frozen=True, slots=True)
class ObservedStep:
    """`Step` 接口的实现。

    Attributes:
        span: 阶段的链路片段。
        caller: 身份、绑定与预算。
        telemetry: 观测入口。
    """

    span: Span
    caller: Caller
    telemetry: Telemetry

    def note(self, **facts: str | int | float | bool) -> None:
        """补充数量、版本等事实。

        Args:
            facts: 名称与取值。
        """
        self.span.set_attributes(facts)

    def content(self, *, input: object = None, output: object = None) -> None:
        """在应用实例允许时补充正文。

        Args:
            input: 输入；None 表示不记录。
            output: 输出；None 表示不记录。
        """
        self.span.set_attributes(self.caller.content(input=input, output=output))

    def tokens(self, model: str, input_tokens: int | None, output_tokens: int | None) -> None:
        """上报一次由业务代码自行完成的模型调用。

        Args:
            model: 模型名。
            input_tokens: 输入令牌；没有报告为 None。
            output_tokens: 输出令牌；没有报告为 None。
        """
        self.span.set_attribute("gen_ai.request.model", model)
        self.caller.meter.count_tokens(input_tokens, output_tokens)
        self.telemetry.count_tokens(self.span, model, input_tokens, output_tokens)
