"""判分并得出报告。报告包含全部执行记录，结论可以由任何人重新计算核对。

报告格式与一致性比较改编自 Harnessix evalkit，来源见仓库根目录 PROVENANCE.md。
"""

import asyncio
from collections import Counter
from datetime import UTC, datetime
from typing import Self

from pydantic import AwareDatetime, Field, model_validator

from agentweft_eval.contracts import Contract, Digest, Identifier
from agentweft_eval.dataset import Case
from agentweft_eval.errors import EvaluationError
from agentweft_eval.evidence import Evidence
from agentweft_eval.graders import Grader
from agentweft_eval.plan import Plan, Slot
from agentweft_eval.suite import Suite
from agentweft_eval.trials import Score, Trial
from agentweft_eval.verdict import Verdict, judge


# 完整报告。
class Report(Contract):
    # 冻结的计划。
    plan: Plan
    # 全部位置的执行记录，已判分。
    trials: tuple[Trial, ...]
    # 结论。
    verdict: Verdict
    # 报告生成时刻。
    completed_at: AwareDatetime

    @model_validator(mode="after")
    def _follows_plan(self) -> Self:
        """核对记录完整覆盖计划，且计划早于全部执行。

        Returns:
            自身。

        Raises:
            ValueError: 任何一项不一致。
        """
        if tuple(trial.slot for trial in self.trials) != self.plan.slots():
            raise ValueError("执行记录没有按计划完整覆盖全部位置")
        digest = self.plan.digest
        if any(trial.plan_digest != digest for trial in self.trials):
            raise ValueError("执行记录不属于当前计划")
        starts = [trial.started_at for trial in self.trials if trial.started_at is not None]
        if any(start < self.plan.created_at for start in starts):
            raise ValueError("存在早于计划冻结的执行")
        return self

    @model_validator(mode="after")
    def _is_recomputable(self) -> Self:
        """核对分数来源，并重新计算结论。

        Returns:
            自身。

        Raises:
            ValueError: 任何一项不一致。
        """
        known = {grader.grader_id for grader in self.plan.graders}
        if any(score.grader_id not in known for trial in self.trials for score in trial.scores):
            raise ValueError("分数来自计划外的判分器")
        if judge(self.plan, self.trials) != self.verdict:
            raise ValueError("结论与执行记录不一致")
        return self


async def grade(suite: Suite, evidence: Evidence) -> Report:
    """判分并得出结论。

    Args:
        suite: 评测声明，必须与冻结时一致。
        evidence: 证据目录。

    Returns:
        报告。

    Raises:
        EvaluationError: 判分失败，或证据被改动。
    """
    plan = evidence.plan()
    suite.require_unchanged(plan)
    cases = {case.item_id: case for case in suite.cases()}
    gate = asyncio.Semaphore(suite.concurrency)

    async def score(slot: Slot) -> Trial:
        """为一个位置判分。"""
        trial = evidence.trial(plan, slot)
        async with gate:
            scores = await _scores(suite.graders, evidence, trial, cases[slot.item_id])
        return trial.model_copy(update={"scores": scores})

    trials = tuple(await asyncio.gather(*map(score, plan.slots())))
    return Report(
        plan=plan, trials=trials, verdict=judge(plan, trials), completed_at=datetime.now(UTC)
    )


async def _scores(
    graders: tuple[Grader, ...], evidence: Evidence, trial: Trial, case: Case
) -> tuple[Score, ...]:
    """依次运行全部判分器。

    Args:
        graders: 判分器。
        evidence: 证据目录。
        trial: 执行记录。
        case: 用例。

    Returns:
        全部分数；没有回答时为空。

    Raises:
        EvaluationError: 判分器给出了其他判分器的分数。
    """
    answer = evidence.answer(trial)
    if answer is None:
        return ()
    scores: list[Score] = []
    for grader in graders:
        produced = await grader.grade(case, answer, trial.slot)
        if any(item.grader_id != grader.spec.grader_id for item in produced):
            raise EvaluationError(
                "grader_identity_invalid", f"{grader.spec.grader_id} 给出了其他判分器的分数"
            )
        scores.extend(produced)
    return tuple(scores)


# 两个判分器的一致性，用于确认模型裁判与人工判断相符。
class Consistency(Contract):
    # 参与比较的判分器。
    graders: tuple[Identifier, Identifier]
    # 两者都给出判定的次数。
    compared: int = Field(ge=0)
    # 判定相同的次数。
    agreed: int = Field(ge=0)
    # 扣除偶然一致后的一致性（Cohen's kappa），1 为完全一致，0 相当于随机；无法计算时为 None。
    kappa: float | None
    # 判定不同的位置编号，供逐个复核。
    disagreements: tuple[int, ...]
    # 所依据计划的摘要。
    plan_digest: Digest


def consistency(report: Report, first: str, second: str) -> Consistency:
    """逐次比较两个判分器的通过判定。

    Args:
        report: 报告。
        first: 第一个判分器。
        second: 第二个判分器。

    Returns:
        一致性；只有一方给出判定的执行不计入。

    Raises:
        EvaluationError: 判分器不在计划内。
    """
    if not {first, second} <= {grader.grader_id for grader in report.plan.graders}:
        raise EvaluationError("grader_not_in_plan", "一致性比较需要计划内的两个判分器")
    pairs = {
        trial.slot.slot: (left, right)
        for trial in report.trials
        if (left := trial.score(first)) is not None and (right := trial.score(second)) is not None
    }
    agreed = sum(left == right for left, right in pairs.values())
    return Consistency(
        graders=(first, second),
        compared=len(pairs),
        agreed=agreed,
        kappa=_kappa(list(pairs.values()), agreed),
        disagreements=tuple(slot for slot, (left, right) in pairs.items() if left != right),
        plan_digest=report.plan.digest,
    )


def _kappa(pairs: list[tuple[bool | float, bool | float]], agreed: int) -> float | None:
    """计算 Cohen's kappa。

    Args:
        pairs: 每次执行的两个判定。
        agreed: 判定相同的次数。

    Returns:
        一致性；没有数据，或双方始终给出同一判定时为 None。
    """
    if not pairs:
        return None
    count = len(pairs)
    left, right = (Counter(bool(pair[side]) for pair in pairs) for side in (0, 1))
    chance = sum(left[value] * right[value] for value in (True, False)) / count**2
    return None if chance == 1 else (agreed / count - chance) / (1 - chance)
