"""通用判分器。业务规则可以自己实现 `Grader`，或把一个函数交给 `RuleGrader`。

判分器读取的内容统一为 `{"output": 业务结果, "error": 错误正文}`，路径用点号分隔，
例如 `output.items`。用例没有标注所需内容时不给出判定，结论会是待验证，不会当作通过。
"""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

from pydantic import Field, JsonValue, ValidationError

from agentweft_eval.contracts import Contract, Identifier
from agentweft_eval.dataset import Case
from agentweft_eval.errors import EvaluationError
from agentweft_eval.files import read_bytes
from agentweft_eval.plan import GraderSpec, Slot
from agentweft_eval.trials import PASSED, Answer, Score


class Grader(Protocol):
    """为一次执行判分。必须能被并发调用。

    Attributes:
        spec: 编号与版本，写入计划。规则变化时必须改变版本。
    """

    spec: GraderSpec

    async def grade(self, case: Case, answer: Answer, slot: Slot) -> tuple[Score, ...]:
        """判分。

        Args:
            case: 用例，包含标注。
            answer: 被测系统的回答。
            slot: 执行位置。不要用组别影响判分，裁判不应知道回答来自哪个版本。

        Returns:
            分数，其中名为 `passed` 的是通过判定；不能判定时返回空元组。
        """
        ...


def lookup(document: JsonValue, path: str) -> JsonValue:
    """按点号路径取值。

    Args:
        document: JSON 对象。
        path: 路径。

    Returns:
        取值；路径不存在时为 None。
    """
    for name in path.split("."):
        if not isinstance(document, dict):
            return None
        document = document.get(name)
    return document


def _document(answer: Answer) -> dict[str, JsonValue]:
    """把回答转换成判分器读取的格式。

    Args:
        answer: 被测系统的回答。

    Returns:
        只包含业务结果与错误的对象。
    """
    return {"output": answer.output, "error": answer.error}


class RuleGrader:
    """用一个函数判定是否通过。

    Attributes:
        spec: 编号与版本。
        rule: 判定函数；返回 None 表示不能判定。
    """

    def __init__(self, grader_id: str, version: str, rule: "Rule") -> None:
        """绑定判定函数。

        Args:
            grader_id: 判分器编号。
            version: 规则版本。
            rule: 判定函数。
        """
        self.spec = GraderSpec(grader_id=grader_id, version=version)
        self.rule = rule

    async def grade(self, case: Case, answer: Answer, slot: Slot) -> tuple[Score, ...]:
        """执行判定函数。

        Args:
            case: 用例。
            answer: 回答。
            slot: 执行位置。

        Returns:
            通过判定；不能判定时为空。
        """
        verdict = self.rule(case, answer)
        if verdict is None:
            return ()
        return (Score(grader_id=self.spec.grader_id, name=PASSED, value=verdict),)


# 判定函数：输入用例与回答，返回是否通过。
type Rule = Callable[[Case, Answer], bool | None]


def matches(*, exact: bool = False, tolerance: float = 0.0) -> Rule:
    """与标注比较。标注格式为 `{"output": …}` 或 `{"error": {"code": …}}`。

    Args:
        exact: 是否要求全部字段相同。False 时只比较标注中写出的字段。
        tolerance: 数值允许的绝对误差。

    Returns:
        判定函数。标注的是业务结果时，被测系统报错即为不通过。
    """

    def rule(case: Case, answer: Answer) -> bool | None:
        """比较一个回答。"""
        labels = case.expected if isinstance(case.expected, dict) else {}
        # 标注中还可能有其他判分器使用的内容，例如参考轨迹。
        expected: dict[str, JsonValue] = {
            key: labels[key] for key in ("output", "error") if key in labels
        }
        if not expected:
            return None
        if "error" not in expected and answer.error is not None:
            return False
        actual: dict[str, JsonValue] = {key: _document(answer)[key] for key in expected}
        return same(expected, actual, exact=exact, tolerance=tolerance)

    return rule


def same(
    expected: JsonValue, actual: JsonValue, *, exact: bool = False, tolerance: float = 0.0
) -> bool:
    """逐层比较两份内容。

    Args:
        expected: 期望内容。
        actual: 实际内容。
        exact: 是否要求没有多余字段。
        tolerance: 数值允许的绝对误差。

    Returns:
        是否一致。
    """
    if isinstance(expected, dict) and isinstance(actual, dict):
        same_fields = (
            expected.keys() == actual.keys() if exact else expected.keys() <= actual.keys()
        )
        return same_fields and all(
            same(value, actual[key], exact=exact, tolerance=tolerance)
            for key, value in expected.items()
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            same(left, right, exact=exact, tolerance=tolerance)
            for left, right in zip(expected, actual, strict=True)
        )
    return _same_value(expected, actual, tolerance)


def _same_value(expected: JsonValue, actual: JsonValue, tolerance: float) -> bool:
    """比较两个单值。

    Args:
        expected: 期望值。
        actual: 实际值。
        tolerance: 数值允许的绝对误差。

    Returns:
        是否一致；整数与小数按数值比较，其余类型必须相同。
    """
    if _is_number(expected) and _is_number(actual):
        return math.isclose(
            cast(float, expected), cast(float, actual), rel_tol=0, abs_tol=tolerance
        )
    return type(expected) is type(actual) and expected == actual


def _is_number(value: JsonValue) -> bool:
    """判断是否为数值。布尔值不算。

    Args:
        value: JSON 值。

    Returns:
        是否为数值。
    """
    return isinstance(value, int | float) and not isinstance(value, bool)


def cites_only(cited: str, evidence: str) -> Rule:
    """引用必须来自已取得的证据。

    Args:
        cited: 引用编号列表的路径。
        evidence: 证据编号列表的路径。

    Returns:
        判定函数。没有引用或缺少任一列表时为不通过。
    """

    def rule(_: Case, answer: Answer) -> bool:
        """核对一个回答。"""
        used, available = (lookup(_document(answer), path) for path in (cited, evidence))
        if not isinstance(used, list) or not isinstance(available, list):
            return False
        return bool(used) and all(item in available for item in used)

    return rule


class SetGrader:
    """比较两个集合，给出召回率与准确率。用于检索结果、命中的表与字段等。

    Attributes:
        spec: 编号与版本。
        path: 集合在回答与标注中的路径。
        recall: 通过所需的召回率。
        precision: 通过所需的准确率。
    """

    def __init__(
        self,
        grader_id: str,
        version: str,
        path: str,
        *,
        recall: float = 1.0,
        precision: float = 0.0,
    ) -> None:
        """绑定路径与通过线。

        Args:
            grader_id: 判分器编号。
            version: 规则版本。
            path: 集合的路径，例如 `output.tables`。
            recall: 通过所需的召回率。
            precision: 通过所需的准确率。
        """
        self.spec = GraderSpec(grader_id=grader_id, version=version)
        self.path = path
        self.recall = recall
        self.precision = precision

    async def grade(self, case: Case, answer: Answer, slot: Slot) -> tuple[Score, ...]:
        """计算召回率与准确率。

        Args:
            case: 用例。
            answer: 回答。
            slot: 执行位置。

        Returns:
            `recall`、`precision` 与通过判定；没有标注时为空。
        """
        expected = lookup(case.expected, self.path)
        if not isinstance(expected, list):
            return ()
        found = lookup(_document(answer), self.path)
        wanted, actual = set(map(str, expected)), set(map(str, found or []))  # type: ignore[arg-type]
        hits = len(wanted & actual)
        recall = hits / len(wanted) if wanted else 1.0
        # 什么都没有返回：没有该返回的内容时算对，否则算错。
        precision = hits / len(actual) if actual else float(not wanted)
        name = self.spec.grader_id
        return (
            Score(grader_id=name, name="recall", value=recall),
            Score(grader_id=name, name="precision", value=precision),
            Score(
                grader_id=name,
                name=PASSED,
                value=recall >= self.recall and precision >= self.precision,
            ),
        )


# 判分文件中的一行。
class Mark(Contract):
    # 位置编号。
    slot: int = Field(ge=0)
    # 是否通过。
    passed: bool
    # 判分人的代号，不使用姓名或邮箱。
    by: Identifier
    # 说明。
    note: str | None = Field(default=None, max_length=500)


class RecordedGrader:
    """读取别处完成的判分，主要用于人工判分。

    Attributes:
        spec: 编号与版本。
        path: JSONL 文件，一行一个 `Mark`。
    """

    def __init__(self, grader_id: str, version: str, path: Path) -> None:
        """绑定判分文件。文件可以在执行完成之后才产生。

        Args:
            grader_id: 判分器编号。
            version: 判分规则版本。
            path: 判分文件。
        """
        self.spec = GraderSpec(grader_id=grader_id, version=version)
        self.path = path
        self._marks: dict[int, Mark] | None = None

    async def grade(self, case: Case, answer: Answer, slot: Slot) -> tuple[Score, ...]:
        """查找该位置的判分。

        Args:
            case: 用例。
            answer: 回答。
            slot: 执行位置。

        Returns:
            通过判定；没有判分时为空。
        """
        if self._marks is None:
            self._marks = self._read()
        mark = self._marks.get(slot.slot)
        if mark is None:
            return ()
        name = self.spec.grader_id
        return (Score(grader_id=name, name=PASSED, value=mark.passed, note=mark.note),)

    def _read(self) -> dict[int, Mark]:
        """读取判分文件。

        Returns:
            按位置编号索引的判分；文件还不存在时为空。

        Raises:
            EvaluationError: 格式不正确，或同一位置重复判分。
        """
        if not self.path.exists():
            return {}
        marks: dict[int, Mark] = {}
        for number, line in enumerate(read_bytes(self.path).splitlines(), start=1):
            if not line.strip():
                continue
            try:
                mark = Mark.model_validate_json(line)
            except ValidationError:
                raise EvaluationError(
                    "marks_invalid", f"{self.path.name} 第 {number} 行格式不正确"
                ) from None
            if mark.slot in marks:
                raise EvaluationError("marks_invalid", f"位置 {mark.slot} 重复判分")
            marks[mark.slot] = mark
        return marks
