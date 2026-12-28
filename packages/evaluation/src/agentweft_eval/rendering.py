"""把报告转换成给人看的摘要。只包含编号与数值，不包含业务正文。"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from statistics import fmean

from agentweft_eval.plan import Criterion
from agentweft_eval.report import Report
from agentweft_eval.trials import Trial
from agentweft_eval.verdict import Decision, Finding

# 结论的中文名称。
_LABELS = {Decision.PASS: "通过", Decision.FAIL: "不通过", Decision.INCONCLUSIVE: "待验证"}
# 最多列出多少次退步的执行，其余只给出数量。
_MAX_REGRESSIONS = 20


def render(report: Report) -> str:
    """生成摘要。

    Args:
        report: 报告。

    Returns:
        Markdown 文本。
    """
    sections = (_summary, _reasons, _scores, _by_label, _regressions, _states)
    return "\n".join(line for section in sections for line in section(report)) + "\n"


def _summary(report: Report) -> Iterator[str]:
    """结论与全部判据。

    Args:
        report: 报告。

    Yields:
        文本行。
    """
    plan, verdict = report.plan, report.verdict
    yield f"# {plan.name}：{_LABELS[verdict.decision]}"
    yield ""
    yield (
        f"数据集 {plan.dataset.name}@{plan.dataset.version}，{len(plan.dataset.items)} 个用例，"
        f"每组各执行 {plan.attempts} 次。计划 `{plan.digest[:19]}`，"
        f"冻结于 {plan.created_at:%Y-%m-%d %H:%M %Z}。"
    )
    criteria = {criterion.name: criterion for criterion in plan.criteria}
    groups = (("", verdict.findings), ("（基线自比）", verdict.control))
    yield from _table(
        ("判据", "结论", "新版本", "基线", "变差", "变差上界", "允许差值", "绝对要求", "原因"),
        (
            _finding(item, criteria[item.criterion], note)
            for note, findings in groups
            for item in findings
        ),
    )


def _finding(item: Finding, criterion: Criterion, note: str) -> Sequence[str]:
    """生成一条判据的单元格。

    Args:
        item: 判据结果。
        criterion: 判据。
        note: 附加说明。

    Returns:
        各单元格。
    """
    numbers = (item.candidate, item.baseline, item.loss, item.loss_upper)
    limits = (criterion.margin, criterion.limit)
    values = map(_number, (*numbers, *limits))
    scope = f"（仅 {criterion.label}）" if criterion.label else ""
    return (f"{item.criterion}{scope}{note}", _LABELS[item.decision], *values, item.reason)


def _reasons(report: Report) -> Iterator[str]:
    """红线违反与待验证的原因。

    Args:
        report: 报告。

    Yields:
        文本行；都没有时为空。
    """
    verdict = report.verdict
    if verdict.violations:
        yield from ("", "触碰红线：", "")
        yield from (f"- {item.grader_id}，位置 {item.slot}" for item in verdict.violations)
    if verdict.problems:
        yield from ("", "还不能得出结论的原因：", "")
        yield from (f"- {problem}" for problem in verdict.problems)


def _scores(report: Report) -> Iterator[str]:
    """全部分数的平均值。没有写入判据的分数也在这里，只供参考，不影响结论。

    Args:
        report: 报告。

    Yields:
        文本行。
    """
    values: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for trial in report.trials:
        for score in trial.scores:
            values[score.grader_id, score.name][trial.slot.arm_id].append(float(score.value))
    arms = _arms(report)
    rows = [(*key, *(_mean(by_arm.get(arm, ())) for arm in arms)) for key, by_arm in values.items()]
    if rows:
        yield from _table(("判分器", "分数", *arms), rows)


def _by_label(report: Report) -> Iterator[str]:
    """按标签分组的通过率，用于发现只在某一类用例上的退步。

    Args:
        report: 报告。

    Yields:
        文本行；数据集没有标签时为空。
    """
    labels = {item.item_id: item.labels for item in report.plan.dataset.items}
    values: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for grader_id, trial, passed in _verdicts(report):
        for label in labels[trial.slot.item_id]:
            values[label, grader_id][trial.slot.arm_id].append(passed)
    arms = _arms(report)
    rows = [(*key, *(_mean(by_arm.get(arm, ())) for arm in arms)) for key, by_arm in values.items()]
    if rows:
        yield from _table(("标签", "判分器", *arms), sorted(rows))


def _regressions(report: Report) -> Iterator[str]:
    """基线通过而新版本没有通过的执行，供逐个查看。

    Args:
        report: 报告。

    Yields:
        文本行；没有退步时为空。
    """
    plan = report.plan
    passed = {
        (grader_id, trial.slot.item_id, trial.slot.attempt): value
        for grader_id, trial, value in _verdicts(report)
        if trial.slot.arm_id == plan.baseline
    }
    found = [
        (grader_id, trial.slot.item_id, str(trial.slot.slot), trial.trace_id or "—")
        for grader_id, trial, value in _verdicts(report)
        if trial.slot.arm_id == plan.candidate
        and not value
        and passed.get((grader_id, trial.slot.item_id, trial.slot.attempt))
    ]
    if found:
        yield from ("", f"基线通过、新版本没有通过的执行共 {len(found)} 次：")
        yield from _table(("判分器", "用例", "位置", "链路编号"), found[:_MAX_REGRESSIONS])


def _states(report: Report) -> Iterator[str]:
    """各组别的执行状态。

    Args:
        report: 报告。

    Yields:
        文本行。
    """
    states = Counter((trial.slot.arm_id, trial.status) for trial in report.trials)
    rows = ((arm, status, str(count)) for (arm, status), count in sorted(states.items()))
    yield from _table(("组别", "执行状态", "次数"), rows)


def _verdicts(report: Report) -> Iterator[tuple[str, Trial, bool]]:
    """列出每次执行的全部有效判定。

    Args:
        report: 报告。

    Yields:
        判分器编号、执行记录与是否通过。
    """
    for grader in report.plan.graders:
        for trial in report.trials:
            passed = trial.passed(grader.grader_id)
            if passed is not None:
                yield grader.grader_id, trial, passed


def _arms(report: Report) -> list[str]:
    """列出组别，新版本在前。

    Args:
        report: 报告。

    Returns:
        组别编号。
    """
    plan = report.plan
    return [arm for arm in (plan.candidate, plan.baseline, plan.control) if arm is not None]


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> Iterator[str]:
    """生成表格，前面留一个空行。

    Args:
        header: 表头。
        rows: 各行。

    Yields:
        文本行。
    """
    yield from ("", f"| {' | '.join(header)} |", f"|{'---|' * len(header)}")
    yield from (f"| {' | '.join(row)} |" for row in rows)


def _mean(values: Sequence[float]) -> str:
    """计算平均值。

    Args:
        values: 数值。

    Returns:
        文本；没有数值时为短横线。
    """
    return _number(fmean(values) if values else None)


def _number(value: float | None) -> str:
    """格式化数值。

    Args:
        value: 数值。

    Returns:
        四位有效数字，一千及以上写到整数；没有时为短横线。
    """
    if value is None:
        return "—"
    # 加 0 使负零显示为 0。
    return f"{value + 0:.4g}" if abs(value) < 1000 else f"{value:.0f}"
