"""把 openevals 的评测函数作为判分器：模型裁判、参考轨迹匹配、JSON 比较等。

模型裁判的判定需要先与人工判分对照（见 `consistency`），一致性足够后才能用于判据。
"""

import json
from collections.abc import Mapping, Sequence
from importlib.metadata import version
from inspect import isawaitable
from typing import Any, Literal, cast

from openai import AsyncOpenAI
from openevals.llm import create_async_llm_as_judge
from openevals.types import EvaluatorResult, SimpleAsyncEvaluator, SimpleEvaluator
from pydantic import Field, JsonValue, TypeAdapter, ValidationError

from agentweft_eval.contracts import Contract, ShortText
from agentweft_eval.dataset import Case
from agentweft_eval.digest import content_digest
from agentweft_eval.errors import EvaluationError
from agentweft_eval.plan import GraderSpec, Slot
from agentweft_eval.trials import PASSED, Answer, Score

# openevals 的评测函数，同步与异步均可。
type Evaluator = SimpleEvaluator | SimpleAsyncEvaluator
# 评测对象：业务结果，或执行过程中的工具调用与写动作。
type Subject = Literal["output", "steps"]
# 评测函数除评测对象外需要的内容：用例输入与标注。
type Extra = Literal["inputs", "reference_outputs"]


# 数据集中参考轨迹的一项，写在标注的 `steps` 中。
class ExpectedStep(Contract):
    # 工具或写动作的名称。
    name: ShortText
    # 工具参数；写动作不采集参数，应省略。
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


# 提示词中可以引用的其他内容。
_EXTRAS: tuple[Extra, ...] = ("inputs", "reference_outputs")
# 参考轨迹的格式。
_REFERENCE = TypeAdapter(list[ExpectedStep])


class OpenEvalsGrader:
    """执行一个 openevals 评测函数。

    Attributes:
        spec: 编号与版本。
        evaluator: 评测函数。
        subject: 评测对象。
        needs: 还需要的内容。
        threshold: 分数不低于该值时通过。
    """

    def __init__(
        self,
        grader_id: str,
        version: str,
        evaluator: Evaluator,
        *,
        subject: Subject = "output",
        needs: Sequence[Extra] = ("reference_outputs",),
        threshold: float = 1.0,
    ) -> None:
        """绑定评测函数。

        Args:
            grader_id: 判分器编号。
            version: 规则版本，评测函数或参数变化时必须改变。
            evaluator: openevals 的 `create_…_evaluator` 等函数创建的评测函数。
            subject: 评测对象。
            needs: 评测函数还需要的内容；需要标注而用例没有时不给出判定。
            threshold: 分数不低于该值时通过。
        """
        self.spec = GraderSpec(grader_id=grader_id, version=version)
        self.evaluator = evaluator
        self.subject = subject
        self.needs = needs
        self.threshold = threshold

    async def grade(self, case: Case, answer: Answer, slot: Slot) -> tuple[Score, ...]:
        """执行评测函数。

        Args:
            case: 用例。标注的 `output` 或 `steps` 作为参考。
            answer: 回答。
            slot: 执行位置，不会交给评测函数。

        Returns:
            分数与通过判定；缺少评测对象或标注时为空。

        Raises:
            EvaluationError: 评测函数失败，例如裁判没有给出有效判定。
        """
        outputs = answer.output if self.subject == "output" else _actual_steps(answer)
        extras = {"inputs": case.input, "reference_outputs": self._reference(case)}
        contents = {"outputs": outputs} | {name: extras[name] for name in self.needs}
        if any(value is None for value in contents.values()):
            return ()
        try:
            pending = self.evaluator(**contents)
            produced = await pending if isawaitable(pending) else pending
            # 逐字段给分的评测函数返回列表，需要设置汇总方式，否则没有唯一的总分。
            [result] = produced if isinstance(produced, list) else [produced]
            score = result["score"]
        except Exception as error:
            raise EvaluationError(
                "grader_failed",
                f"判分器 {self.spec.grader_id} 在位置 {slot.slot} 失败: {type(error).__name__}",
            ) from error
        name = self.spec.grader_id
        passed = Score(grader_id=name, name=PASSED, value=score >= self.threshold)
        if isinstance(score, bool):
            return (passed,)
        return (Score(grader_id=name, name="score", value=score), passed)

    def _reference(self, case: Case) -> Any:
        """读取用例中与评测对象对应的标注。

        Args:
            case: 用例。

        Returns:
            标注；没有时为 None。

        Raises:
            EvaluationError: 参考轨迹的格式不正确。
        """
        labels = case.expected if isinstance(case.expected, dict) else {}
        label = labels.get(self.subject)
        if label is None or self.subject == "output":
            return label
        try:
            steps = _REFERENCE.validate_python(label)
        except ValidationError:
            raise EvaluationError(
                "dataset_invalid", f"用例 {case.item_id} 的参考轨迹无效"
            ) from None
        return _messages([(step.name, step.arguments) for step in steps])


def judge(
    grader_id: str,
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    *,
    subject: Subject = "output",
) -> OpenEvalsGrader:
    """创建模型裁判，按一条标准给出是否符合。多条标准应创建多个裁判，报告才能看出哪一条不符合。

    Args:
        grader_id: 判分器编号。
        client: 模型客户端。
        model: 裁判模型名称，应固定到具体版本。
        prompt: 提示词，用 `{inputs}`、`{outputs}` 与 `{reference_outputs}` 引用内容。
            可以直接使用 `openevals.prompts` 中的提示词。
        subject: 评测对象。

    Returns:
        判分器；模型、提示词或 openevals 的版本变化时，判分器版本随之变化。
    """
    # 评测库的类型声明只写了同步客户端，实现同样支持异步客户端。
    evaluate = create_async_llm_as_judge(prompt=prompt, judge=cast(Any, client), model=model)

    async def readable(**contents: Any) -> EvaluatorResult | list[EvaluatorResult]:
        """先转换成文字：评测库会把中文写成转义字符。"""
        texts = {name: json.dumps(value, ensure_ascii=False) for name, value in contents.items()}
        return cast(EvaluatorResult, await evaluate(**texts))

    return OpenEvalsGrader(
        grader_id,
        content_digest([version("openevals"), model, prompt, subject]),
        readable,
        subject=subject,
        needs=[name for name in _EXTRAS if f"{{{name}}}" in prompt],
    )


def _actual_steps(answer: Answer) -> list[dict[str, Any]] | None:
    """列出实际的工具调用与写动作。

    Args:
        answer: 回答。

    Returns:
        评测库使用的消息；没有采集到步骤或工具参数时为 None。
    """
    if answer.steps is None:
        return None
    calls = answer.calls()
    if any(step.kind == "tool" and step.arguments is None for step in calls):
        return None
    return _messages([(step.name, step.arguments or {}) for step in calls])


def _messages(calls: Sequence[tuple[str, JsonValue | Mapping[str, JsonValue]]]) -> list[Any]:
    """转换成评测库使用的消息，每次调用一条。

    Args:
        calls: 名称与参数。

    Returns:
        对话补全格式的消息。
    """
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        }
        for name, arguments in calls
    ]
