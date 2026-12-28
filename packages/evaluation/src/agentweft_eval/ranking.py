"""排序质量：命中的内容排得越靠前分数越高。用于检索结果，配合 `OpenEvalsGrader` 使用。

标注是应命中内容的列表，或“内容到相关程度”的对象，例如 `{"a": 2, "b": 1}`；列表相当于程度都是 1。
每个函数只给出一个用例的分数；在判据中使用 `Metric.SCORE` 得到平均值，即常说的 NDCG@k、MAP 与 MRR。
"""

import math
from collections.abc import Callable
from typing import Any

from openevals.types import EvaluatorResult, SimpleEvaluator
from pydantic import JsonValue

from agentweft_eval.errors import EvaluationError
from agentweft_eval.graders import lookup

# 由返回内容的相关程度与理想排序的相关程度得出分数，两者都已截断。
type _Formula = Callable[[list[float], list[float]], float]


def ndcg(path: str, *, at: int | None = None) -> SimpleEvaluator:
    """归一化折损累计增益：第 n 位得 (2^相关程度 - 1)/log2(n+1) 分，再除以理想排序的得分。

    Args:
        path: 内容在回答与标注中的路径，例如 `items`。标注中的顺序没有影响。
        at: 只看前多少个；None 表示全部。

    Returns:
        评测函数。
    """
    return _evaluator("ndcg", path, at, lambda found, ideal: _gain(found) / _gain(ideal))


def average_precision(path: str, *, at: int | None = None) -> SimpleEvaluator:
    """平均准确率：在每个命中的位置计算准确率，再除以应命中的数量，应命中的数量最多按 `at` 计。

    Args:
        path: 内容在回答与标注中的路径，规则同 `ndcg`。
        at: 只看前多少个；None 表示全部。

    Returns:
        评测函数。
    """

    def formula(found: list[float], ideal: list[float]) -> float:
        """计算得分。"""
        places = [place for place, grade in enumerate(found, start=1) if grade]
        return sum(count / place for count, place in enumerate(places, start=1)) / len(ideal)

    return _evaluator("average_precision", path, at, formula)


def reciprocal_rank(path: str, *, at: int | None = None) -> SimpleEvaluator:
    """倒数排名：第一个命中位置的倒数，没有命中为 0。

    Args:
        path: 内容在回答与标注中的路径，规则同 `ndcg`。
        at: 只看前多少个；None 表示全部。

    Returns:
        评测函数。
    """

    def formula(found: list[float], ideal: list[float]) -> float:
        """计算得分。"""
        return next((1 / place for place, grade in enumerate(found, start=1) if grade), 0.0)

    return _evaluator("reciprocal_rank", path, at, formula)


def _gain(grades: list[float]) -> float:
    """计算折损累计增益。

    Args:
        grades: 按名次排列的相关程度。

    Returns:
        折损累计增益。
    """
    return sum((2**grade - 1) / math.log2(place + 1) for place, grade in enumerate(grades, start=1))


def _relevance(label: JsonValue, path: str) -> dict[str, float]:
    """读取标注中各项内容的相关程度。

    Args:
        label: 标注。
        path: 内容的路径，用于说明错误。

    Returns:
        内容到相关程度，只含相关的内容，不为空。

    Raises:
        EvaluationError: 不是列表或对象、没有相关的内容，或相关程度不是非负数。
    """
    grades = dict.fromkeys(map(str, label), 1.0) if isinstance(label, list) else label
    if not isinstance(grades, dict) or not any(grades.values()):
        raise EvaluationError("dataset_invalid", f"标注中的 {path} 没有应命中的内容")
    relevant: dict[str, float] = {}
    for name, grade in grades.items():
        if not isinstance(grade, int | float) or grade < 0:
            raise EvaluationError("dataset_invalid", f"标注中 {path} 的相关程度必须是非负数")
        if grade:
            relevant[name] = grade
    return relevant


def _evaluator(name: str, path: str, at: int | None, formula: _Formula) -> SimpleEvaluator:
    """创建 openevals 格式的评测函数。

    Args:
        name: 指标名。
        path: 内容的路径。
        at: 只看前多少个。
        formula: 计分公式。

    Returns:
        评测函数。
    """

    def evaluate(*, outputs: Any, reference_outputs: Any = None, **_: Any) -> EvaluatorResult:
        """为一个回答计分。"""
        relevance = _relevance(lookup(reference_outputs, path), path)
        returned = lookup(outputs, path)
        # 重复返回同一内容只算一次。
        ranked = dict.fromkeys(map(str, returned if isinstance(returned, list) else []))
        found = [relevance.get(item, 0.0) for item in ranked]
        score = formula(found[:at], sorted(relevance.values(), reverse=True)[:at])
        return EvaluatorResult(
            key=name, score=score, comment=None, metadata=None, source_run_id=None
        )

    return evaluate
