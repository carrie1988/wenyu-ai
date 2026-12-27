"""评测测试共用的数据集、被测函数与评测声明。"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import JsonValue

from agentweft_eval import (
    Answer,
    Arm,
    Case,
    Criterion,
    Grader,
    Metric,
    Response,
    RuleGrader,
    Slot,
    Suite,
    Usage,
    matches,
)
from agentweft_eval.evidence import Evidence
from agentweft_eval.report import Report, grade
from agentweft_eval.runner import run

# 一次执行的响应方式：输入用例，返回响应，或抛出异常。
type Behaviour = Callable[[Case], Response]


# 每次执行的用量。
USAGE = Usage(input_tokens=10, output_tokens=5)


def right(case: Case) -> Response:
    """给出与标注一致的回答。

    Args:
        case: 用例。

    Returns:
        正确的响应。
    """
    assert isinstance(case.expected, dict)
    return Response("completed", Answer(output=case.expected["output"]), USAGE)


def wrong(case: Case) -> Response:
    """给出错误的回答。

    Args:
        case: 用例。

    Returns:
        错误的响应。
    """
    return Response("completed", Answer(output={"value": -1}), USAGE)


def wrong_for(*numbers: int) -> Behaviour:
    """只在指定用例上答错。

    Args:
        numbers: 用例序号。

    Returns:
        响应方式。
    """
    names = {f"q{number:03d}" for number in numbers}
    return lambda case: wrong(case) if case.item_id in names else right(case)


class FunctionTarget:
    """由函数决定响应的被测系统。

    Attributes:
        behave: 响应方式，测试可以中途更换。
        asked: 按顺序记录的用例编号与幂等键。
    """

    def __init__(self, behave: Behaviour) -> None:
        """绑定响应方式。

        Args:
            behave: 响应方式。
        """
        self.behave = behave
        self.asked: list[tuple[str, str]] = []

    async def ask(self, case: Case, key: str) -> Response:
        """执行一个用例。

        Args:
            case: 用例。
            key: 稳定标识。

        Returns:
            响应。
        """
        self.asked.append((case.item_id, key))
        return self.behave(case)


def dataset(directory: Path, count: int, labels: Mapping[int, str] | None = None) -> Path:
    """生成数据集。

    Args:
        directory: 目录。
        count: 用例数。
        labels: 用例序号到标签。

    Returns:
        数据集文件。
    """
    lines: list[dict[str, JsonValue]] = [
        {
            "item_id": f"q{number:03d}",
            "input": {"number": number},
            "expected": {"output": {"value": number}},
            "labels": [labels[number]] if labels and number in labels else [],
        }
        for number in range(count)
    ]
    path = directory / "cases.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), "utf-8")
    return path


def arm(name: str, behave: Behaviour) -> Arm:
    """声明一个由函数决定响应的版本。

    Args:
        name: 组别编号。
        behave: 响应方式。

    Returns:
        被测版本。
    """
    return Arm(arm_id=name, system="demo", version=name, target=FunctionTarget(behave))


# 与标注比较的判分器。
CORRECT = RuleGrader("correct", "1", matches())
# 通过率最多下降 5 个百分点。
WITHIN_5_POINTS = Criterion(
    name="correct", metric=Metric.PASS_RATE, grader_id="correct", margin=0.05
)


def suite(
    path: Path,
    candidate: Behaviour,
    baseline: Behaviour | None = right,
    *,
    control: Behaviour | None = None,
    criteria: tuple[Criterion, ...] = (WITHIN_5_POINTS,),
    graders: tuple[Grader, ...] = (CORRECT,),
    **options: Any,
) -> Suite:
    """声明一次评测。

    Args:
        path: 数据集文件。
        candidate: 新版本的响应方式。
        baseline: 旧版本的响应方式；None 表示没有。
        control: 对照组的响应方式；None 表示没有。
        criteria: 判据。
        graders: 判分器。
        options: `Suite` 的其他参数。

    Returns:
        评测声明。
    """
    return Suite(
        name="demo",
        dataset=path,
        dataset_version="1",
        candidate=arm("new", candidate),
        baseline=arm("old", baseline) if baseline else None,
        control=arm("same", control) if control else None,
        graders=graders,
        criteria=criteria,
        **options,
    )


async def evaluate(declared: Suite, directory: Path) -> Report:
    """完整执行一次评测。

    Args:
        declared: 评测声明。
        directory: 证据目录。

    Returns:
        报告。
    """
    evidence = Evidence(directory)
    evidence.freeze(declared.plan())
    await run(declared, evidence)
    return await grade(declared, evidence)


# 判分测试使用的执行位置。
SLOT = Slot(slot=0, arm_id="new", item_id="q000", attempt=0)
