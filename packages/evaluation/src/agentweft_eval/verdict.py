"""由全部执行记录得出结论：通过、不通过或待验证。

规则与 `docs/02-验收目标.md` 第 2 节一致。缺数据、样本不足、测量不可靠都是待验证，不算通过。
"""

from collections.abc import Sequence
from enum import StrEnum

import numpy as np

from agentweft_eval.contracts import Contract, Digest, Identifier
from agentweft_eval.plan import Criterion, Metric, Plan
from agentweft_eval.statistics import Values, bounded_mean_limits, resampled_limits
from agentweft_eval.trials import Trial

# 得出“通过”至少需要的用例数。
MIN_ITEMS = 20
# 估计分位数时，超过该分位数的执行至少需要的次数。
MIN_TAIL = 5


# 结论。
class Decision(StrEnum):
    # 有足够证据满足要求。
    PASS = "pass"  # noqa: S105 不是密码
    # 有足够证据不满足要求，或触碰红线。
    FAIL = "fail"
    # 证据不足。
    INCONCLUSIVE = "inconclusive"


# 一条判据的结果。
class Finding(Contract):
    # 判据名称。
    criterion: Identifier
    # 结论。
    decision: Decision
    # 结论的原因。
    reason: str
    # 参与计算的用例数。
    items: int = 0
    # 新版本的取值；没有计算为 None。
    candidate: float | None = None
    # 基线的取值；没有基线或没有计算为 None。
    baseline: float | None = None
    # 相对基线变差的量，正数表示变差。
    loss: float | None = None
    # 变差量的单侧 95% 上界，不超过允许差值才算通过。
    loss_upper: float | None = None


# 一次红线违反。
class Violation(Contract):
    # 红线判分器编号。
    grader_id: Identifier
    # 位置编号，用于查找证据。
    slot: int


# 整个评测的结论。
class Verdict(Contract):
    # 所依据计划的摘要。
    plan_digest: Digest
    # 总结论。
    decision: Decision
    # 每条判据的结果。
    findings: tuple[Finding, ...]
    # 对照组与基线比较的结果；没有对照组时为空。
    control: tuple[Finding, ...]
    # 全部红线违反。
    violations: tuple[Violation, ...]
    # 导致待验证的其他原因。
    problems: tuple[str, ...]


def judge(plan: Plan, trials: Sequence[Trial]) -> Verdict:
    """得出结论。

    Args:
        plan: 冻结的计划。
        trials: 全部位置的执行记录，已判分。

    Returns:
        结论与依据。
    """
    findings = tuple(
        _evaluate(criterion, _covered(plan, criterion, trials), plan.candidate, plan.baseline)
        for criterion in plan.criteria
    )
    control: tuple[Finding, ...] = ()
    if plan.control is not None:
        control = tuple(
            _evaluate(
                criterion.model_copy(update={"limit": None}),
                _covered(plan, criterion, trials),
                plan.control,
                plan.baseline,
            )
            for criterion in plan.criteria
            if criterion.margin is not None
        )
    violations, problems = _check_red_lines(plan, trials)
    if any(finding.decision is not Decision.PASS for finding in control):
        problems.append("基线与自己对比没有通过，测量不可靠")
    decisions = {finding.decision for finding in findings}
    if violations or Decision.FAIL in decisions:
        decision = Decision.FAIL
    elif problems or Decision.INCONCLUSIVE in decisions:
        decision = Decision.INCONCLUSIVE
    else:
        decision = Decision.PASS
    return Verdict(
        plan_digest=plan.digest,
        decision=decision,
        findings=findings,
        control=control,
        violations=tuple(violations),
        problems=tuple(problems),
    )


def undecidable(plan: Plan) -> tuple[Finding, ...]:
    """找出用例太少的判据：各版本完全一致且全部满分时，仍然不能通过。

    Args:
        plan: 评测计划，不需要执行记录。

    Returns:
        这些判据在上述情况下的结果。
    """
    arms = 1 if plan.baseline is None else 2
    findings = (
        # 满分为 1；耗时与令牌同样取 1，低于任何实际的要求。
        _assess(criterion, [np.ones((len(plan.covered(criterion)), plan.attempts))] * arms)
        for criterion in plan.criteria
    )
    return tuple(finding for finding in findings if finding.decision is not Decision.PASS)


def _covered(plan: Plan, criterion: Criterion, trials: Sequence[Trial]) -> list[Trial]:
    """选出一条判据需要计算的执行。

    Args:
        plan: 冻结的计划。
        criterion: 判据。
        trials: 全部执行记录。

    Returns:
        用例带有判据标签的执行。
    """
    items = plan.covered(criterion)
    return [trial for trial in trials if trial.slot.item_id in items]


def _check_red_lines(plan: Plan, trials: Sequence[Trial]) -> tuple[list[Violation], list[str]]:
    """查找红线违反，以及没有红线判定的执行。

    Args:
        plan: 冻结的计划。
        trials: 全部执行记录。

    Returns:
        违反列表，以及导致待验证的原因。
    """
    violations, problems = [], []
    mine = [trial for trial in trials if trial.slot.arm_id == plan.candidate]
    for grader_id in plan.red_lines:
        # 只看判分器的明确判定：系统报错不等于触碰红线，但也不能证明没有触碰。
        scores = {trial.slot.slot: trial.score(grader_id) for trial in mine}
        violations += [
            Violation(grader_id=grader_id, slot=slot)
            for slot, value in scores.items()
            if value is False
        ]
        if unknown := sum(value is None for value in scores.values()):
            problems.append(f"红线 {grader_id} 有 {unknown} 次执行没有判定")
    return violations, problems


def _evaluate(
    criterion: Criterion, trials: Sequence[Trial], candidate: str, baseline: str | None
) -> Finding:
    """评判一条判据。

    Args:
        criterion: 判据。
        trials: 全部执行记录。
        candidate: 被评判的组别。
        baseline: 基线组别；None 表示没有。

    Returns:
        判据结果。
    """
    arms = [arm for arm in (candidate, baseline) if arm is not None]
    tables = [_table(criterion, trials, arm) for arm in arms]
    unknown = sum(int(np.isnan(table).sum()) for table in tables)
    if unknown:
        return _undecided(criterion, f"{unknown} 次执行没有有效取值")
    return _assess(criterion, tables)


def _assess(criterion: Criterion, tables: Sequence[Values]) -> Finding:
    """样本足够时与要求比较。

    Args:
        criterion: 判据。
        tables: 新版本，以及可选的基线；没有缺失值。

    Returns:
        判据结果。
    """
    items, attempts = tables[0].shape
    if items < MIN_ITEMS:
        return _undecided(criterion, f"用例少于 {MIN_ITEMS} 个")
    if criterion.quantile and items * attempts * (1 - criterion.quantile) < MIN_TAIL:
        return _undecided(criterion, f"样本不足以估计 P{criterion.quantile * 100:g}")
    return _compare(criterion, tables)


def _undecided(criterion: Criterion, reason: str) -> Finding:
    """生成待验证的结果。

    Args:
        criterion: 判据。
        reason: 原因。

    Returns:
        判据结果。
    """
    return Finding(criterion=criterion.name, decision=Decision.INCONCLUSIVE, reason=reason)


def _table(criterion: Criterion, trials: Sequence[Trial], arm: str) -> Values:
    """取出一个组别的全部取值。

    Args:
        criterion: 判据。
        trials: 全部执行记录。
        arm: 组别编号。

    Returns:
        行是用例、列是重复执行的数组；没有有效取值的位置为 NaN。
    """
    rows: dict[str, dict[int, float]] = {}
    for trial in trials:
        if trial.slot.arm_id == arm:
            value = _value(criterion, trial)
            rows.setdefault(trial.slot.item_id, {})[trial.slot.attempt] = (
                float("nan") if value is None else float(value)
            )
    return np.array([[row[key] for key in sorted(row)] for _, row in sorted(rows.items())])


def _value(criterion: Criterion, trial: Trial) -> float | None:
    """取出一次执行的取值。

    Args:
        criterion: 判据。
        trial: 执行记录。

    Returns:
        取值；没有有效取值时为 None。
    """
    match criterion.metric:
        case Metric.PASS_RATE:
            return trial.passed(criterion.grader_id or "")
        case Metric.SCORE:
            score = trial.score(criterion.grader_id or "", criterion.score_name or "")
            # 被测系统报错时得不到分数，按最低分计，责任在被测系统。
            failed = trial.status in ("system_error", "timeout")
            return 0.0 if score is None and failed else score
        case Metric.TOKENS:
            return trial.usage.total
        case Metric.LATENCY_MS:
            return None if trial.status == "infra_error" else trial.duration_ms


def _measure(criterion: Criterion, table: Values) -> Values:
    """计算一批数据的统计量。

    Args:
        criterion: 判据。
        table: 最后两维是用例与重复执行的数组。

    Returns:
        每个批次一个数值。
    """
    flat = table.reshape(*table.shape[:-2], -1)
    if criterion.quantile is not None:
        return np.asarray(np.quantile(flat, criterion.quantile, axis=-1))
    return np.asarray(flat.mean(axis=-1))


def _limits(criterion: Criterion, tables: Sequence[Values], sign: float) -> tuple[float, float]:
    """计算统计量的置信界：一个组别时为它的取值，两个组别时为变差的量。

    Args:
        criterion: 判据。
        tables: 新版本，以及可选的基线。
        sign: 越高越好为 -1，越低越好为 1。

    Returns:
        单侧下界与上界。
    """
    paired = len(tables) == 2
    if criterion.metric in (Metric.PASS_RATE, Metric.SCORE):
        means = [table.mean(axis=1) for table in tables]
        values = sign * (means[0] - means[1]) if paired else means[0]
        return bounded_mean_limits(values.tolist(), -1.0 if paired else 0.0, 1.0)

    def statistic(batch: Sequence[Values]) -> Values:
        """计算一批重采样数据的统计量或变差的量。"""
        first = _measure(criterion, batch[0])
        return sign * (first - _measure(criterion, batch[1])) if paired else first

    return resampled_limits(tables, statistic)


def _compare(criterion: Criterion, tables: Sequence[Values]) -> Finding:
    """与允许差值和绝对水平比较。

    Args:
        criterion: 判据。
        tables: 新版本，以及可选的基线；没有缺失值。

    Returns:
        判据结果。
    """
    higher_is_better = criterion.metric in (Metric.PASS_RATE, Metric.SCORE)
    sign = -1.0 if higher_is_better else 1.0
    values = [float(_measure(criterion, table)) for table in tables]
    loss = loss_upper = None
    outcomes: list[tuple[Decision, str]] = []
    if criterion.margin is not None:
        lower, loss_upper = _limits(criterion, tables, sign)
        loss = sign * (values[0] - values[1])
        outcomes.append(_decide(lower, loss_upper, criterion.margin, "相对基线的变差", "允许差值"))
    if criterion.limit is not None:
        lower, upper = _limits(criterion, tables[:1], sign)
        if higher_is_better:
            # 统一成“越低越好”再比较。
            lower, upper = -upper, -lower
        outcomes.append(_decide(lower, upper, sign * criterion.limit, "取值", "要求的绝对水平"))
    order = (Decision.FAIL, Decision.INCONCLUSIVE, Decision.PASS)
    decision, reason = min(outcomes, key=lambda outcome: order.index(outcome[0]))
    return Finding(
        criterion=criterion.name,
        decision=decision,
        reason=reason,
        items=len(tables[0]),
        candidate=values[0],
        baseline=values[1] if len(values) == 2 else None,
        loss=loss,
        loss_upper=loss_upper,
    )


def _decide(
    lower: float, upper: float, allowed: float, what: str, bar: str
) -> tuple[Decision, str]:
    """按置信界得出结论。数值统一为越低越好。

    Args:
        lower: 单侧 95% 下界。
        upper: 单侧 95% 上界。
        allowed: 界限。
        what: 被比较的内容。
        bar: 界限的名称。

    Returns:
        结论与原因。
    """
    if upper <= allowed:
        return Decision.PASS, f"{what}在{bar}之内"
    if lower > allowed:
        return Decision.FAIL, f"{what}超出{bar}"
    return Decision.INCONCLUSIVE, f"{what}的置信区间跨过{bar}，需要更多用例"
