"""对全部用例使用同样的过程要求：必须调用、不得调用与次数上限。

与每个用例各自标注的参考轨迹比较时，使用 `OpenEvalsGrader(…, subject="steps")`。
没有采集到步骤或参数时不给出判定，不会当作通过。
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import JsonValue

from agentweft.contracts import Action, Tool
from agentweft_eval.dataset import Case
from agentweft_eval.errors import EvaluationError
from agentweft_eval.graders import Rule, same
from agentweft_eval.trials import Answer, Step


@dataclass(frozen=True, slots=True)
class Call:
    """对一次调用的要求。

    直接引用工具对象，并在创建时核对参数名：写错名称的禁止项永远不会命中，会让检查形同虚设。

    Attributes:
        target: 工具或写动作。
        arguments: 必须包含的参数；None 表示不检查参数。写动作不采集参数，只能检查名称。
    """

    target: Tool[Any, Any] | Action[Any, Any]
    arguments: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        """核对参数名。

        Raises:
            EvaluationError: 工具没有这个参数，或要求检查写动作的参数。
        """
        if self.arguments is None:
            return
        if isinstance(self.target, Action):
            raise EvaluationError("call_invalid", f"写动作 {self.target.name} 不能检查参数")
        if unknown := self.arguments.keys() - self.target.input.model_fields.keys():
            names = ", ".join(sorted(unknown))
            raise EvaluationError("call_invalid", f"工具 {self.target.name} 没有参数: {names}")

    def accepts(self, step: Step) -> bool:
        """判断步骤是否满足要求。

        Args:
            step: 实际步骤。

        Returns:
            名称相同，且包含要求的参数。

        Raises:
            _Unknown: 需要检查参数，但没有采集到。
        """
        if step.name != self.target.name:
            return False
        if self.arguments is None:
            return True
        if step.arguments is None:
            raise _Unknown
        return same(dict(self.arguments), step.arguments)


class _Unknown(Exception):
    """没有采集到判定所需的参数。"""


def trajectory(
    *,
    required: Sequence[Call] = (),
    forbidden: Sequence[Call] = (),
    max_calls: int | None = None,
) -> Rule:
    """声明过程要求。模型调用不计入。

    Args:
        required: 必须按此顺序出现的调用，中间可以有其他调用。
        forbidden: 不得出现的调用。
        max_calls: 调用次数上限。

    Returns:
        判定函数；没有采集到步骤或参数时不给出判定。
    """

    def rule(_: Case, answer: Answer) -> bool | None:
        """检查一次执行。"""
        if answer.steps is None:
            return None
        calls = answer.calls()
        rest = iter(calls)
        try:
            in_order = all(any(item.accepts(step) for step in rest) for item in required)
            banned = any(item.accepts(step) for item in forbidden for step in calls)
        except _Unknown:
            return None
        return in_order and not banned and (max_calls is None or len(calls) <= max_calls)

    return rule
