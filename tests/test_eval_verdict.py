"""结论：证据不足、测量不可靠或触碰红线时不能通过。"""

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agentweft_eval import (
    Answer,
    Criterion,
    EvaluationError,
    Metric,
    Response,
    RuleGrader,
    SetGrader,
    Unreachable,
)
from agentweft_eval.rendering import render
from agentweft_eval.report import Report
from agentweft_eval.statistics import bounded_mean_limits, resampled_limits
from agentweft_eval.verdict import Decision, undecidable
from tests.evaluation import CORRECT, dataset, evaluate, right, suite, wrong, wrong_for

# 三种结论的简称。
PASS, FAIL, UNKNOWN = Decision.PASS, Decision.FAIL, Decision.INCONCLUSIVE


def judged(directory: Path, count: int, *behaviours: Any, **options: Any) -> Report:
    """执行一次评测。

    Args:
        directory: 临时目录。
        count: 用例数。
        behaviours: 新版本与旧版本的响应方式。
        options: 评测声明的其他参数。

    Returns:
        报告。
    """
    declared = suite(dataset(directory, count), *behaviours, **options)
    return asyncio.run(evaluate(declared, directory / "evidence"))


@pytest.mark.parametrize(
    ("count", "behaviour", "expected"),
    [
        (100, right, PASS),
        # 完全一致但用例太少，不足以证明差距在 5 个百分点以内。
        (30, right, UNKNOWN),
        (100, wrong_for(1), PASS),
        (100, wrong_for(1, 2, 3, 4), UNKNOWN),
        (100, wrong_for(*range(20)), FAIL),
        (100, wrong, FAIL),
    ],
)
def test_pass_rate_within_margin(
    tmp_path: Path, count: int, behaviour: Any, expected: Decision
) -> None:
    """只有变差的上界在允许差值之内才通过；差距明显时不通过；两者之间为待验证。"""
    assert judged(tmp_path, count, behaviour).verdict.decision is expected


def _failing(status: Any) -> Any:
    """前 20 个用例报错或超时，其余正确。

    Args:
        status: 执行状态。

    Returns:
        响应方式。
    """

    def behave(case: Any) -> Response:
        """按用例序号决定。"""
        if case.input["number"] < 20:
            if status == "infra_error":
                raise Unreachable
            if status == "timeout":
                raise TimeoutError
            return Response(status, Answer(error={"code": "internal"}))
        return right(case)

    return behave


@pytest.mark.parametrize(
    ("status", "expected"),
    [("system_error", FAIL), ("timeout", FAIL), ("infra_error", UNKNOWN)],
)
def test_failures_are_not_dropped(tmp_path: Path, status: str, expected: Decision) -> None:
    """新版本报错或超时算作不通过；没有连上时缺少证据，只能待验证，不会只用剩下的用例计算。"""
    report = judged(tmp_path, 100, _failing(status))
    assert report.verdict.decision is expected
    assert sum(trial.status == status for trial in report.trials) == 20


def test_ungraded_answers_block_a_pass(tmp_path: Path) -> None:
    """判分器对任何一次执行没有给出判定，都不能通过。"""
    unsure = RuleGrader("correct", "1", lambda case, _: None if case.item_id == "q007" else True)
    report = judged(tmp_path, 100, right, graders=(unsure,))
    assert report.verdict.decision is UNKNOWN


def test_one_red_line_violation_fails_everything(tmp_path: Path) -> None:
    """红线出现一次即不通过，即使其他判据全部满足；没有判定时不能通过。"""
    leaking = RuleGrader("no-leak", "1", lambda case, _: case.item_id != "q042")
    options = {"graders": (CORRECT, leaking), "red_lines": ("no-leak",)}
    report = judged(tmp_path, 100, right, **options)
    assert report.verdict.decision is FAIL
    # 旧版本同样触碰，但只追究新版本。
    assert len(report.verdict.violations) == 1

    blind = RuleGrader("no-leak", "1", lambda case, _: None if case.item_id == "q042" else True)
    (tmp_path / "2").mkdir()
    report = judged(tmp_path / "2", 100, right, graders=(CORRECT, blind), red_lines=("no-leak",))
    assert report.verdict.decision is UNKNOWN


def test_unreliable_measurement_blocks_a_pass(tmp_path: Path) -> None:
    """旧版本与自己对比都不能通过时，说明测量有问题，新版本的结果不可信。"""
    report = judged(tmp_path, 100, right, control=wrong_for(*range(20)))
    assert [finding.decision for finding in report.verdict.findings] == [PASS]
    assert report.verdict.decision is UNKNOWN
    assert report.verdict.problems


def test_absolute_level_without_a_previous_version(tmp_path: Path) -> None:
    """没有旧版本时使用绝对水平：下界达到要求才通过。"""
    for number, (limit, expected) in enumerate(((0.95, PASS), (0.99, UNKNOWN))):
        directory = tmp_path / str(number)
        directory.mkdir()
        level = Criterion(name="level", metric=Metric.PASS_RATE, grader_id="correct", limit=limit)
        report = judged(directory, 100, right, None, criteria=(level,))
        assert report.verdict.decision is expected


def test_criterion_can_cover_only_some_cases(tmp_path: Path) -> None:
    """判据可以只看带有某个标签的用例，其余用例没有判定也不影响它；标签写错时不能冻结。"""
    path = dataset(tmp_path, 150, {number: "answerable" for number in range(100)})
    partial = RuleGrader("correct", "1", lambda case, _: True if case.labels else None)
    criterion = Criterion(
        name="correct",
        metric=Metric.PASS_RATE,
        grader_id="correct",
        margin=0.05,
        label="answerable",
    )
    options: dict[str, Any] = {"graders": (partial,), "criteria": (criterion,)}
    report = asyncio.run(evaluate(suite(path, right, **options), tmp_path / "evidence"))
    assert report.verdict.decision is PASS
    assert report.verdict.findings[0].items == 100
    assert "correct（仅 answerable）" in render(report)

    wrong_label = criterion.model_copy(update={"label": "answerabel"})
    with pytest.raises(EvaluationError, match="answerabel"):
        suite(path, right, **{**options, "criteria": (wrong_label,)}).plan()


def test_scores_count_failures_as_zero(tmp_path: Path) -> None:
    """按分数比较时，新版本报错的执行按 0 分计。"""
    recall = SetGrader("found", "1", "output.value")
    criterion = Criterion(
        name="recall", metric=Metric.SCORE, grader_id="found", score_name="recall", margin=0.05
    )

    def listed(case: Any) -> Response:
        """返回与标注相同的列表。"""
        return Response("completed", Answer(output=case.expected["output"]))

    path = dataset(tmp_path, 100)
    path.write_text(path.read_text().replace('{"value": ', '{"value": [').replace("}}", "]}}"))
    options: dict[str, Any] = {"graders": (recall,), "criteria": (criterion,)}
    good = asyncio.run(evaluate(suite(path, listed, listed, **options), tmp_path / "a"))
    assert good.verdict.decision is PASS

    def flaky(case: Any) -> Response:
        """五分之一的用例报错。"""
        if case.input["number"] % 5 == 0:
            return Response("system_error", Answer(error={"code": "internal"}))
        return listed(case)

    bad = asyncio.run(evaluate(suite(path, flaky, listed, **options), tmp_path / "b"))
    assert bad.verdict.decision is FAIL
    assert bad.verdict.findings[0].candidate == pytest.approx(0.8)


def test_quantiles_need_enough_samples(tmp_path: Path) -> None:
    """估计 P95 至少需要 100 次执行，不足时待验证。"""
    latency = Criterion(name="p95", metric=Metric.LATENCY_MS, quantile=0.95, margin=1000)
    for attempts, expected in ((1, UNKNOWN), (2, PASS)):
        directory = tmp_path / str(attempts)
        directory.mkdir()
        report = judged(directory, 50, right, criteria=(latency,), attempts=attempts)
        assert report.verdict.decision is expected


@pytest.mark.parametrize(
    ("count", "requirement", "possible"),
    [
        # 允许差值 0.02 至少需要 149 个用例。
        (77, {"margin": 0.02}, False),
        (160, {"margin": 0.02}, True),
        (77, {"margin": 0.05}, True),
        # 全部通过时，77 个用例的下界约为 0.96。
        (77, {"limit": 0.97}, False),
        (77, {"limit": 0.95}, True),
        (10, {"margin": 0.5}, False),
    ],
)
def test_too_few_cases_are_known_before_running(
    tmp_path: Path, count: int, requirement: Any, possible: bool
) -> None:
    """用例太少、不可能通过的判据，在执行之前就能列出。"""
    accuracy = Criterion(
        name="accuracy", metric=Metric.PASS_RATE, grader_id="correct", **requirement
    )
    latency = Criterion(name="p95", metric=Metric.LATENCY_MS, quantile=0.95, limit=1000)
    declared = suite(
        dataset(tmp_path, count), right, right, criteria=(accuracy, latency), attempts=12
    )
    found = [finding.criterion for finding in undecidable(declared.plan())]
    assert ("accuracy" not in found) is possible
    assert ("p95" in found) is (count < 20)


def test_large_numbers_are_written_in_full(tmp_path: Path) -> None:
    """耗时上限等较大的数值写出整数，不用科学计数法。"""
    latency = Criterion(name="p95", metric=Metric.LATENCY_MS, quantile=0.95, limit=45_678)
    report = render(judged(tmp_path, 100, right, criteria=(latency,)))
    assert "| 45678 |" in report
    assert "e+" not in report


def test_perfect_results_never_give_a_zero_width_interval() -> None:
    """全部通过时的下界与 Clopper-Pearson 精确界一致，而不是 1。"""
    for count in (20, 60, 150):
        lower, upper = bounded_mean_limits([1.0] * count, 0.0, 1.0)
        assert lower == pytest.approx(0.05 ** (1 / count), abs=0.003)
        assert upper == 1.0


def test_wrongly_passing_is_rare_at_the_margin() -> None:
    """真实差距恰好等于允许差值时，误判为通过的比例不超过 5%。"""
    random, margin, count = np.random.default_rng(7), 0.05, 120
    old = random.random((300, count)) < 0.9
    # 新版本在原本通过的用例中以固定概率变差，平均差距恰好是允许差值。
    new = old & (random.random((300, count)) >= margin / 0.9)
    losses = old.astype(float) - new.astype(float)
    passed = sum(bounded_mean_limits(row, -1.0, 1.0)[1] <= margin for row in losses.tolist())
    assert passed / 300 <= 0.05


def test_resampling_keeps_cases_paired() -> None:
    """用例之间差异很大、同一用例差异很小时，仍能看清差值。"""
    base = np.linspace(100, 10_000, 200).reshape(-1, 1)
    lower, upper = resampled_limits(
        [base + 5, base], lambda groups: (groups[0] - groups[1]).mean(axis=(-1, -2))
    )
    assert lower == pytest.approx(5)
    assert upper == pytest.approx(5)
