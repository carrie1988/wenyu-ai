"""执行与证据：中断后可以继续，但不能靠重跑或改动得到想要的结论。"""

import asyncio
import json
import subprocess
import sys
from argparse import Namespace
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from typing import Any

import httpx2
import pytest

from agentweft_eval import Case, Criterion, EvaluationError, Metric, Response, RuleGrader
from agentweft_eval import __main__ as command_line
from agentweft_eval.evidence import Evidence
from agentweft_eval.files import read_model, write_model
from agentweft_eval.langfuse import publish_scores
from agentweft_eval.rendering import render
from agentweft_eval.report import Report, consistency, grade
from agentweft_eval.runner import run
from agentweft_eval.targets import Unreachable
from tests.evaluation import (
    CORRECT,
    WITHIN_5_POINTS,
    FunctionTarget,
    dataset,
    evaluate,
    right,
    suite,
    wrong,
    wrong_for,
)

# 没有旧版本时使用的绝对水平判据。
ALL_CORRECT = Criterion(name="correct", metric=Metric.PASS_RATE, grader_id="correct", limit=0.5)


def _target(arm: Any) -> FunctionTarget:
    """取出一个版本的被测函数。

    Args:
        arm: 被测版本。

    Returns:
        被测函数。
    """
    assert isinstance(arm.target, FunctionTarget)
    return arm.target


def test_versions_alternate_on_each_case(tmp_path: Path) -> None:
    """同一用例的各版本相邻执行并轮换先后，环境波动对各版本影响相同。"""
    slots = suite(dataset(tmp_path, 4), right, attempts=2).plan().slots()
    pairs = [(slots[n], slots[n + 1]) for n in range(0, len(slots), 2)]
    assert all((a.item_id, a.attempt) == (b.item_id, b.attempt) for a, b in pairs)
    assert {(a.arm_id, b.arm_id) for a, b in pairs} == {("new", "old"), ("old", "new")}
    assert sum(a.arm_id == "new" for a, _ in pairs) == len(pairs) / 2


def test_only_unreachable_slots_run_again(tmp_path: Path) -> None:
    """没有连上的可以重跑；答错的不能重跑，避免反复执行直到答对。"""

    def unreachable(case: Case) -> Response:
        """第二个用例连不上，第三个用例答错。"""
        if case.item_id == "q001":
            raise Unreachable
        return wrong(case) if case.item_id == "q002" else right(case)

    async def scenario() -> None:
        """第一次执行后恢复正常，再执行一次。"""
        declared, evidence = suite(dataset(tmp_path, 4), unreachable), Evidence(tmp_path / "e")
        evidence.freeze(declared.plan())
        assert await run(declared, evidence) == 8
        target = _target(declared.candidate)
        first = dict(target.asked)
        target.behave, target.asked = right, []
        assert await run(declared, evidence) == 1
        # 重跑使用同样的幂等键，被测系统可以识别为同一次请求。
        assert target.asked == [("q001", first["q001"])]
        report = await grade(declared, evidence)
        wrongs = [t.slot.item_id for t in report.trials if t.passed("correct") is False]
        assert wrongs == ["q002"]

    asyncio.run(scenario())


def test_interrupted_evaluation_continues(tmp_path: Path) -> None:
    """执行到一半退出后，已有结果保留，只补没有执行的位置。"""

    async def scenario() -> None:
        """第 6 次请求时中断。"""
        count = 0

        def crash(case: Case) -> Response:
            """模拟执行进程中途出错。"""
            nonlocal count
            count += 1
            if count == 6:
                raise RuntimeError
            return right(case)

        declared = suite(dataset(tmp_path, 10), crash, concurrency=1)
        evidence = Evidence(tmp_path / "e")
        evidence.freeze(declared.plan())
        with pytest.raises(ExceptionGroup):
            await run(declared, evidence)
        done = len(list((tmp_path / "e" / "trials").iterdir()))
        assert 0 < done < 20
        assert await run(declared, evidence) == 20 - done

    asyncio.run(scenario())


def test_slow_answers_time_out(tmp_path: Path) -> None:
    """超过时限的执行记为超时，算作不通过。"""

    class Slow:
        """一直不返回的被测系统。"""

        async def ask(self, case: Case, key: str) -> Response:
            """等待。

            Args:
                case: 用例。
                key: 稳定标识。

            Returns:
                不会返回。
            """
            await asyncio.sleep(60)
            return right(case)

    declared = suite(dataset(tmp_path, 3), right, timeout_s=0.05)
    object.__setattr__(declared.candidate, "target", Slow())
    report = asyncio.run(evaluate(declared, tmp_path / "e"))
    mine = [trial for trial in report.trials if trial.slot.arm_id == "new"]
    assert {(trial.status, trial.passed("correct")) for trial in mine} == {("timeout", False)}


def test_criteria_cannot_change_after_freezing(tmp_path: Path) -> None:
    """冻结之后修改允许差值、数据或判分规则，都会拒绝继续。"""
    path = dataset(tmp_path, 3)
    evidence = Evidence(tmp_path / "e")
    evidence.freeze(suite(path, right).plan())
    with pytest.raises(EvaluationError, match="新的目录"):
        evidence.freeze(suite(path, right).plan())

    wider = WITHIN_5_POINTS.model_copy(update={"margin": 0.5})
    newer = RuleGrader("correct", "2", CORRECT.rule)
    for changed in (suite(path, right, criteria=(wider,)), suite(path, right, graders=(newer,))):
        with pytest.raises(EvaluationError, match="发生变化"):
            asyncio.run(run(changed, evidence))
    path.write_text(path.read_text().replace('"value": 1', '"value": 2'), "utf-8")
    with pytest.raises(EvaluationError, match="dataset"):
        asyncio.run(run(suite(path, right), evidence))


def test_edited_evidence_is_rejected(tmp_path: Path) -> None:
    """改动回答、分数或结论后，报告不能再使用。"""
    declared = suite(dataset(tmp_path, 30), wrong)
    directory = tmp_path / "e"
    report = asyncio.run(evaluate(declared, directory))
    write_model(directory / "report.json", report)
    content = json.loads((directory / "report.json").read_text())

    content["verdict"]["decision"] = "pass"
    (tmp_path / "forged.json").write_text(json.dumps(content))
    with pytest.raises(EvaluationError, match="不一致"):
        read_model(tmp_path / "forged.json", Report)

    # 删掉不利的执行记录同样不行。
    content = json.loads((directory / "report.json").read_text())
    content["trials"] = content["trials"][:-1]
    (tmp_path / "forged.json").write_text(json.dumps(content))
    with pytest.raises(EvaluationError, match="完整覆盖"):
        read_model(tmp_path / "forged.json", Report)

    slot = next(trial.slot.slot for trial in report.trials if trial.slot.arm_id == "new")
    answer = directory / "answers" / f"{slot:06d}.json"
    answer.write_text(answer.read_text().replace("-1", "0"))
    with pytest.raises(EvaluationError, match="登记时不同"):
        asyncio.run(grade(declared, Evidence(directory)))


@pytest.mark.parametrize(
    ("line", "place"),
    [
        ('{"item_id": "a"}', "input"),
        ('{"item_id": "a", "input": 1, "expect": 2}', "expect"),
        ("不是 JSON", "整行"),
    ],
)
def test_dataset_errors_name_the_line(tmp_path: Path, line: str, place: str) -> None:
    """数据集格式错误时指出行号与字段；编号重复时拒绝。"""
    path = dataset(tmp_path, 1)
    path.write_text(path.read_text() + line + "\n", "utf-8")
    with pytest.raises(EvaluationError, match=f"第 2 行无效: {place}"):
        suite(path, right).plan()


def test_duplicate_cases_and_incomplete_declarations_are_rejected(tmp_path: Path) -> None:
    """用例编号重复、引用不存在的判分器、没有基线却使用允许差值，都不能冻结。"""
    path = dataset(tmp_path, 1)
    unknown = WITHIN_5_POINTS.model_copy(update={"grader_id": "missing"})
    invalid = (
        suite(path, right, criteria=(unknown,)),
        suite(path, right, None),
        suite(path, right, red_lines=("missing",)),
    )
    for declared in invalid:
        with pytest.raises(EvaluationError):
            declared.plan()
    path.write_text(path.read_text() * 2, "utf-8")
    with pytest.raises(EvaluationError, match="重复"):
        suite(path, right).plan()
    with pytest.raises(ValueError, match="至少填写一项"):
        Criterion(name="empty", metric=Metric.TOKENS)


def test_summary_points_to_regressions(tmp_path: Path) -> None:
    """摘要按标签分组，并列出退步的用例；不含业务正文。"""
    path = dataset(tmp_path, 40, {number: "kind:rare" for number in range(4)})
    report = asyncio.run(evaluate(suite(path, wrong_for(0, 1)), tmp_path / "e"))
    text = render(report)
    assert "| kind:rare | correct | 0.5 | 1 |" in text
    assert "基线通过、新版本没有通过的执行共 2 次" in text
    assert "| correct | q000 |" in text
    assert "value" not in text


def test_consistency_between_two_graders(tmp_path: Path) -> None:
    """一致性扣除偶然一致；列出判定不同的位置。"""
    strict = RuleGrader("strict", "1", lambda case, _: case.item_id not in ("q000", "q001"))
    always = RuleGrader("always", "1", lambda *_: True)
    declared = suite(
        dataset(tmp_path, 10), wrong_for(0), None, graders=(CORRECT, strict, always),
        criteria=(Criterion(name="c", metric=Metric.PASS_RATE, grader_id="correct", limit=0.5),),
    )  # fmt: skip
    report = asyncio.run(evaluate(declared, tmp_path / "e"))
    result = consistency(report, "correct", "strict")
    assert (result.compared, result.agreed) == (10, 9)
    # 期望一致率为 (9×8+1×2)/100 = 0.74。
    assert result.kappa == pytest.approx((0.9 - 0.74) / (1 - 0.74))
    assert len(result.disagreements) == 1
    assert consistency(report, "always", "always").kappa is None
    with pytest.raises(EvaluationError):
        consistency(report, "correct", "missing")


def test_scores_are_written_to_the_traces(tmp_path: Path) -> None:
    """分数写到对应链路上，不含问题与回答；重复写回使用相同的编号与时刻，不会多出一份。"""

    def traced(case: Case) -> Response:
        """只有前两个用例带有链路编号。"""
        number = f"{case.item_id:0>32}" if case.item_id in ("q000", "q001") else None
        return replace(right(case), trace_id=number)

    received: list[dict[str, Any]] = []

    def receive(request: httpx2.Request) -> httpx2.Response:
        """保存收到的分数。"""
        assert request.url.path == "/api/public/scores"
        received.append(json.loads(request.content))
        return httpx2.Response(200, json={"id": received[-1]["id"]})

    async def send(handler: Any) -> int:
        """写回一次。"""
        transport = httpx2.MockTransport(handler)
        async with httpx2.AsyncClient(transport=transport, base_url="http://langfuse") as client:
            return await publish_scores(report, client, "staging")

    declared = suite(dataset(tmp_path, 4), traced, None, criteria=(ALL_CORRECT,))
    report = asyncio.run(evaluate(declared, tmp_path / "evidence"))
    assert asyncio.run(send(receive)) == 2
    first = sorted(received, key=lambda body: str(body["traceId"]))
    assert [body["traceId"][-4:] for body in first] == ["q000", "q001"]
    assert (first[0]["name"], first[0]["value"]) == ("correct.passed", 1.0)
    assert (first[0]["dataType"], first[0]["environment"]) == ("BOOLEAN", "staging")
    assert first[0]["metadata"] == {"evaluation": "demo", "arm": "new", "item": "q000"}
    asyncio.run(send(receive))
    assert len({(body["id"], body["timestamp"]) for body in received}) == 2

    with pytest.raises(EvaluationError, match="401"):
        asyncio.run(send(lambda _: httpx2.Response(401)))


def test_evaluation_installs_what_it_imports() -> None:
    """评测包导入框架的运行内核，必须声明对应的依赖，否则单独安装后无法使用。"""
    required = metadata.requires("AgentWeft-Eval") or ()
    assert any(item.startswith("agentweft[runtime]") for item in required)


def test_freezing_names_criteria_that_cannot_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """用例太少时，冻结命令指出不可能通过的判据，但不阻止冻结。"""
    declared = suite(dataset(tmp_path, 30), right, right)
    monkeypatch.setattr(command_line, "load_suite", lambda _: declared)
    arguments = Namespace(command="freeze", suite="a:b", directory=tmp_path / "e")
    assert command_line.execute(arguments) == 0
    assert "判据 correct 的用例太少" in capsys.readouterr().out


def test_command_line_exit_codes(tmp_path: Path) -> None:
    """示例套件从冻结到报告全部通过命令行完成；无法执行时退出码为 3。"""
    name, directory = "examples.notices.evaluation.suite:SUITE", str(tmp_path / "e")

    def command(*arguments: str) -> tuple[int, str]:
        """执行一次命令。"""
        done = subprocess.run(
            [sys.executable, "-m", "agentweft_eval", *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
        return done.returncode, done.stdout + done.stderr

    assert command("run", name, directory)[0] == 3
    assert command("freeze", name, directory)[0] == 0
    # 还没有执行：待验证，而不是通过。
    assert command("report", name, directory)[0] == 2
    assert command("run", name, directory)[0] == 0
    code, text = command("report", name, directory)
    assert (code, "notice-ask-model：通过" in text) == (0, True)
    assert command("consistency", directory, "sources", "real-sources")[0] == 0
    code, text = command("publish", directory)
    assert (code, "LANGFUSE_HOST" in text) == (3, True)
    assert command("freeze", "examples.notices.platform:USERS", directory)[0] == 3
    # 参数写错或意外异常不能被当成“待验证”（2）或“不通过”（1）。
    assert command("report")[0] == 3
    (tmp_path / "e" / "plan.json").write_bytes(b"\xff")
    assert command("report", name, directory)[0] == 3
    assert command("--help")[0] == 0
