"""排序质量：命中的内容排得越靠前分数越高。用于检索结果，配合 `OpenEvalsGrader` 使用。

每个函数只给出一个用例的分数；在判据中使用 `Metric.SCORE` 得到平均值，即常说的 NDCG@k 与 MAP@k。
"""

import math
from collections.abc import Callable
from typing import Any

from openevals.types import EvaluatorResult, SimpleEvaluator

from agentweft_eval.errors import EvaluationError
from agentweft_eval.graders import lookup

# 由每个位置是否命中与应命中的数量得出分数。
type _Formula = Callable[[list[bool], int], float]


def ndcg(path: str, *, at: int) -> SimpleEvaluator:
    """归一化折损累计增益：第 n 位命中得 1/log2(n+1) 分，再除以理想排序的得分。

    Args:
        path: 列表在回答与标注中的路径，例如 `items`。标注中的顺序没有影响。
        at: 只看前多少个。

    Returns:
        评测函数。
    """

    def formula(hits: list[bool], wanted: int) -> float:
        """计算得分。"""
        weights = [1 / math.log2(place + 1) for place in range(1, at + 1)]
        gained = sum(weight for weight, hit in zip(weights, hits, strict=False) if hit)
        return gained / sum(weights[:wanted])

    return _evaluator("ndcg", path, at, formula)


def average_precision(path: str, *, at: int) -> SimpleEvaluator:
    """平均准确率：在每个命中的位置计算准确率，再除以应命中的数量，应命中的数量最多按 `at` 计。

    Args:
        path: 列表在回答与标注中的路径，规则同 `ndcg`。
        at: 只看前多少个。

    Returns:
        评测函数。
    """

    def formula(hits: list[bool], wanted: int) -> float:
        """计算得分。"""
        places = [place for place, hit in enumerate(hits, start=1) if hit]
        return sum(count / place for count, place in enumerate(places, start=1)) / wanted

    return _evaluator("average_precision", path, at, formula)


def _evaluator(name: str, path: str, at: int, formula: _Formula) -> SimpleEvaluator:
    """创建 openevals 格式的评测函数。

    Args:
        name: 指标名。
        path: 列表的路径。
        at: 只看前多少个。
        formula: 计分公式。

    Returns:
        评测函数。
    """

    def evaluate(*, outputs: Any, reference_outputs: Any = None, **_: Any) -> EvaluatorResult:
        """为一个回答计分。"""
        wanted, found = lookup(reference_outputs, path), lookup(outputs, path)
        if not isinstance(wanted, list) or not wanted:
            raise EvaluationError("dataset_invalid", f"标注中的 {path} 不是列表，或没有内容")
        # 重复返回同一内容只算一次。
        ranked = list(dict.fromkeys(map(str, found if isinstance(found, list) else [])))[:at]
        relevant = set(map(str, wanted))
        score = formula([item in relevant for item in ranked], min(len(relevant), at))
        return EvaluatorResult(
            key=name, score=score, comment=None, metadata=None, source_run_id=None
        )

    return evaluate
