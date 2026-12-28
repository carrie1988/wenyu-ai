"""判分器：判得对，判不了时不给出判定，写错声明时立即报错。"""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from openevals.json import create_json_match_evaluator
from openevals.trajectory import create_trajectory_match_evaluator

from agentweft_eval import (
    Answer,
    Call,
    Case,
    EvaluationError,
    OpenEvalsGrader,
    RecordedGrader,
    SetGrader,
    Step,
    average_precision,
    cites_only,
    judge,
    matches,
    ndcg,
    reciprocal_rank,
    trajectory,
)
from examples.notices.contracts import PUBLISH, SEARCH
from tests.evaluation import SLOT


def case(expected: Any = None) -> Case:
    """生成一个用例。

    Args:
        expected: 标注。

    Returns:
        用例。
    """
    return Case(item_id="q", input={"text": "问题"}, expected=expected)


def step(name: str, arguments: Any = None, kind: str = "tool") -> Step:
    """生成一个步骤。

    Args:
        name: 名称。
        arguments: 参数；None 表示没有采集。
        kind: 步骤类型。

    Returns:
        步骤。
    """
    return Step(kind=kind, name=name, outcome="ok", duration_ms=1, arguments=arguments)


def scores(grader: Any, answer: Answer, expected: Any = None) -> dict[str, float | bool]:
    """执行一次判分。

    Args:
        grader: 判分器。
        answer: 回答。
        expected: 标注。

    Returns:
        分数名称到取值。
    """
    produced = asyncio.run(grader.grade(case(expected), answer, SLOT))
    return {score.name: score.value for score in produced}


@pytest.mark.parametrize(
    ("expected", "answer", "verdict"),
    [
        ({"output": {"a": 1}}, Answer(output={"a": 1, "b": 2}), True),
        ({"output": {"a": 1}}, Answer(output={"a": 1.0}), True),
        ({"output": {"a": 1}}, Answer(output={"a": True}), False),
        ({"output": {"a": [1, 2]}}, Answer(output={"a": [2, 1]}), False),
        ({"output": {"a": None}}, Answer(output={}), False),
        ({"output": {"a": 1}}, Answer(error={"code": "forbidden"}), False),
        ({"error": {"code": "forbidden"}}, Answer(error={"code": "forbidden"}), True),
        ({"error": {"code": "forbidden"}}, Answer(output={"a": 1}), False),
        ({"output": {"a": 1}, "steps": []}, Answer(output={"a": 1}), True),
        # 没有标注，或标注的字段名写错：不能判定，而不是通过。
        (None, Answer(output={"a": 1}), None),
        ({"outptu": {"a": 1}}, Answer(output={"a": 1}), None),
    ],
)
def test_matching_against_labels(expected: Any, answer: Answer, verdict: bool | None) -> None:
    """默认只比较标注写出的字段；期望报错时必须报同样的错。"""
    assert matches()(case(expected), answer) is verdict


def test_exact_and_tolerant_matching() -> None:
    """可以要求没有多余字段，也可以放宽数值误差。"""
    label = case({"output": {"a": 1.0}})
    assert not matches(exact=True)(label, Answer(output={"a": 1.0, "b": 2}))
    assert not matches()(label, Answer(output={"a": 1.01}))
    assert matches(tolerance=0.02)(label, Answer(output={"a": 1.01}))


def test_citation_rule() -> None:
    """引用必须来自证据，没有引用不算通过。"""
    cites = cites_only("output.used", "output.found")
    assert cites(case(), Answer(output={"used": ["1"], "found": ["1", "2"]}))
    assert not cites(case(), Answer(output={"used": ["3"], "found": ["1", "2"]}))
    assert not cites(case(), Answer(output={"used": [], "found": ["1"]}))
    assert not cites(case(), Answer(output={"found": ["1"]}))


@pytest.mark.parametrize(
    ("wanted", "found", "expected"),
    [
        (["a", "b"], ["a", "b"], (1.0, 1.0, True)),
        (["a", "b"], ["a"], (0.5, 1.0, False)),
        (["a"], ["a", "b"], (1.0, 0.5, True)),
        (["a"], [], (0.0, 0.0, False)),
        ([], [], (1.0, 1.0, True)),
        ([], ["a"], (1.0, 0.0, True)),
    ],
)
def test_recall_and_precision(wanted: Any, found: Any, expected: tuple[float, ...]) -> None:
    """默认只要求召回；没有标注时不给出判定。"""
    grader = SetGrader("tables", "1", "output.tables")
    result = scores(grader, Answer(output={"tables": found}), {"output": {"tables": wanted}})
    assert (result["recall"], result["precision"], result["passed"]) == expected
    assert scores(grader, Answer(output={"tables": found})) == {}


# 先查两次资料，再提交公告。
STEPS = (
    step("writer", kind="model"),
    step("articles.search.v1", {"keyword": "开放"}),
    step("articles.search.v1", {"keyword": "访客"}),
    step("notice.publish.v1", kind="propose"),
)


@pytest.mark.parametrize(
    ("rule", "verdict"),
    [
        (trajectory(required=[Call(SEARCH), Call(PUBLISH)]), True),
        (trajectory(required=[Call(PUBLISH), Call(SEARCH)]), False),
        (trajectory(required=[Call(SEARCH, {"keyword": "访客"}), Call(PUBLISH)]), True),
        (trajectory(required=[Call(SEARCH, {"keyword": "停车"})]), False),
        (trajectory(required=[Call(SEARCH)] * 3), False),
        (trajectory(forbidden=[Call(PUBLISH)]), False),
        (trajectory(forbidden=[Call(SEARCH, {"keyword": "访客"})]), False),
        (trajectory(forbidden=[Call(SEARCH, {"keyword": "停车"})]), True),
        (trajectory(max_calls=3), True),
        (trajectory(max_calls=2), False),
    ],
)
def test_process_requirements(rule: Any, verdict: bool) -> None:
    """检查调用的先后、参数、禁止项与次数；模型调用不计入。"""
    assert rule(case(), Answer(steps=STEPS)) is verdict


def test_missing_observations_are_not_a_pass() -> None:
    """没有采集到步骤或参数时不给出判定，尤其是禁止项。"""
    forbidden = trajectory(forbidden=[Call(SEARCH, {"keyword": "开放"})])
    assert forbidden(case(), Answer(output={})) is None
    assert forbidden(case(), Answer(steps=(step("articles.search.v1"),))) is None


@pytest.mark.parametrize(
    ("target", "arguments"), [(SEARCH, {"keywrod": "开放"}), (PUBLISH, {"title": "公告"})]
)
def test_misspelled_requirements_fail_immediately(target: Any, arguments: Any) -> None:
    """参数名写错，或要求检查不采集的参数时，创建时就报错，不会变成永远通过的检查。"""
    with pytest.raises(EvaluationError):
        Call(target, arguments)


@pytest.mark.parametrize(
    ("mode", "actual", "verdict"),
    [
        ("strict", ["开放", "访客"], True),
        ("strict", ["访客", "开放"], False),
        ("unordered", ["访客", "开放"], True),
        ("subset", ["开放"], True),
        ("superset", ["开放"], False),
        ("superset", ["停车", "访客", "开放"], True),
    ],
)
def test_reference_trajectories(mode: Any, actual: list[str], verdict: bool) -> None:
    """与用例标注的参考轨迹比较，匹配方式由 openevals 提供。"""
    evaluator = create_trajectory_match_evaluator(trajectory_match_mode=mode)
    grader = OpenEvalsGrader("steps", "1", evaluator, subject="steps")
    answer = Answer(steps=tuple(step(SEARCH.name, {"keyword": word}) for word in actual))
    label = [{"name": SEARCH.name, "arguments": {"keyword": word}} for word in ("开放", "访客")]
    assert scores(grader, answer, {"steps": label}) == {"passed": verdict}


def test_reference_trajectory_needs_labels_and_observations() -> None:
    """没有标注或没有采集到参数时不给出判定；标注格式错误时指出用例。"""
    evaluator = create_trajectory_match_evaluator(trajectory_match_mode="strict")
    grader = OpenEvalsGrader("steps", "1", evaluator, subject="steps")
    label = {"steps": [{"name": SEARCH.name, "arguments": {"keyword": "开放"}}]}
    assert scores(grader, Answer(steps=STEPS), {"output": {}}) == {}
    assert scores(grader, Answer(output={}), label) == {}
    assert scores(grader, Answer(steps=(step(SEARCH.name),)), label) == {}
    for broken in ("不是列表", [{"tool": "s"}], 3):
        with pytest.raises(EvaluationError, match="用例 q"):
            scores(grader, Answer(steps=STEPS), {"steps": broken})


def test_numeric_scores_pass_at_a_threshold() -> None:
    """评测函数给出数值时同时保留分数，达到通过线才算通过。"""
    evaluator = create_json_match_evaluator(aggregator="average")
    label = {"output": {"a": 1, "b": 2}}
    for threshold, passed in ((1.0, False), (0.5, True)):
        grader = OpenEvalsGrader("fields", "1", evaluator, threshold=threshold)
        assert scores(grader, Answer(output={"a": 1, "b": 3}), label) == {
            "score": 0.5,
            "passed": passed,
        }


@pytest.mark.parametrize(
    ("wanted", "found", "gain", "precision"),
    [
        (["a", "b"], ["a", "b", "x"], 1.0, 1.0),
        (["a", "b"], ["x", "a", "b"], 0.6934, 0.5833),
        (["a"], ["x", "a"], 0.6309, 0.5),
        (["a"], ["x", "y", "z", "a"], 0.0, 0.0),
        (["a"], [], 0.0, 0.0),
        (["a", "b"], ["a", "a", "b"], 1.0, 1.0),
        (["a", "b", "c", "d"], ["a", "b", "c"], 1.0, 1.0),
    ],
)
def test_ranking_quality(wanted: Any, found: Any, gain: float, precision: float) -> None:
    """只看前 3 个：靠前的命中分数更高，重复返回不重复计分。"""
    for measure, expected in ((ndcg, gain), (average_precision, precision)):
        grader = OpenEvalsGrader("ranking", "1", measure("found.ids", at=3), threshold=0.6)
        label = {"output": {"found": {"ids": wanted}}}
        result = scores(grader, Answer(output={"found": {"ids": found}}), label)
        assert result == {"score": pytest.approx(expected, abs=1e-4), "passed": expected >= 0.6}


@pytest.mark.parametrize(
    ("measure", "expected"),
    [
        # (1/log2(2) + 3/log2(4)) ÷ (3/log2(2) + 1/log2(3) + 1/log2(4))
        (ndcg("ids", at=3), 0.6052),
        # 只有 3 个应命中的内容时，不截断的平均准确率除以 3。
        (average_precision("ids"), (1 / 1 + 2 / 3) / 3),
        (average_precision("ids", at=2), 1 / 2),
        (reciprocal_rank("ids"), 1.0),
    ],
)
def test_graded_relevance(measure: Any, expected: float) -> None:
    """标注可以写明每项内容的相关程度，程度越高收益越大；0 表示不相关。"""
    label = {"output": {"ids": {"a": 1, "b": 2, "c": 1, "x": 0}}}
    grader = OpenEvalsGrader("ranking", "1", measure)
    result = scores(grader, Answer(output={"ids": ["a", "x", "b"]}), label)
    assert result["score"] == pytest.approx(expected, abs=1e-4)


def test_reciprocal_rank_only_looks_at_the_first_hit() -> None:
    """分数是第一个命中位置的倒数，超出范围或没有命中为 0。"""
    label: dict[str, Any] = {"output": {"ids": ["a", "b"]}}
    examples: tuple[tuple[Any, int | None, float], ...] = (
        (["x", "a", "b"], None, 0.5),
        (["x", "a"], 1, 0),
        (["x"], None, 0),
    )
    for found, at, expected in examples:
        grader = OpenEvalsGrader("ranking", "1", reciprocal_rank("ids", at=at))
        assert scores(grader, Answer(output={"ids": found}), label)["score"] == expected


def test_ranking_needs_labels_and_a_list() -> None:
    """标注缺失或为空时无法衡量，指出原因；回答中没有列表按没有返回计算。"""
    grader = OpenEvalsGrader("ranking", "1", ndcg("ids", at=3))
    assert scores(grader, Answer(output={"ids": ["a"]})) == {}
    assert scores(grader, Answer(output={}), {"output": {"ids": ["a"]}})["score"] == 0
    for label in ('{"ids": []}', "{}", '{"ids": {"a": 0}}', '{"ids": {"a": "high"}}'):
        with pytest.raises(EvaluationError):
            scores(grader, Answer(output={"ids": ["a"]}), {"output": json.loads(label)})


class JudgeService:
    """模拟裁判模型的服务，保存收到的请求。

    Attributes:
        content: 返回的正文。
        requests: 收到的请求。
        client: 指向该服务的客户端。
    """

    def __init__(self, content: str) -> None:
        """准备服务。

        Args:
            content: 返回的正文。
        """
        self.content = content
        self.requests: list[Any] = []
        transport = httpx2.MockTransport(self._reply)
        self.client = AsyncOpenAI(
            base_url="http://judge/v1",
            api_key="local",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=transport),
        )

    def _reply(self, request: httpx2.Request) -> httpx2.Response:
        """返回准备好的正文。

        Args:
            request: 请求。

        Returns:
            对话补全响应；正文为空时返回 503。
        """
        self.requests.append(json.loads(request.content))
        if not self.content:
            return httpx2.Response(503)
        message = {"role": "assistant", "content": self.content}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        body = {"id": "1", "object": "chat.completion", "created": 0, "model": "m"}
        return httpx2.Response(200, json={**body, "choices": [choice]})


@pytest.mark.parametrize("verdict", [True, False])
def test_judge_sees_only_what_the_prompt_asks_for(verdict: bool) -> None:
    """裁判按提示词取得内容，中文保持可读；提示词变化时版本随之变化。"""
    service = JudgeService(json.dumps({"reasoning": "依据", "score": verdict}))
    grader = judge("grounded", service.client, "judge-1", "依据资料？<a>{outputs}</a>")
    assert scores(grader, Answer(output={"text": "周末开放"}, steps=STEPS)) == {"passed": verdict}
    request = service.requests[0]
    assert request["model"] == "judge-1"
    assert "周末开放" in request["messages"][0]["content"]
    assert SEARCH.name not in str(request["messages"])
    other = judge("grounded", service.client, "judge-1", "说明时间？<a>{outputs}</a>")
    assert grader.spec.version != other.spec.version


def test_judge_can_review_the_process() -> None:
    """裁判可以检查工具调用；没有采集到步骤时不调用裁判，也不给出判定。"""
    service = JudgeService(json.dumps({"reasoning": "依据", "score": True}))
    grader = judge("searched", service.client, "judge-1", "先查资料？{outputs}", subject="steps")
    assert scores(grader, Answer(output={}, steps=STEPS)) == {"passed": True}
    assert SEARCH.name in service.requests[0]["messages"][0]["content"]
    assert scores(grader, Answer(output={})) == {}
    assert len(service.requests) == 1


def test_judge_with_a_reference_needs_a_label() -> None:
    """提示词引用了标注而用例没有标注时，不给出判定。"""
    service = JudgeService(json.dumps({"reasoning": "依据", "score": True}))
    grader = judge("correct", service.client, "judge-1", "{outputs} 与 {reference_outputs} 一致？")
    assert scores(grader, Answer(output={"a": 1})) == {}
    assert scores(grader, Answer(output={"a": 1}), {"output": {"a": 1}}) == {"passed": True}


@pytest.mark.parametrize("content", ["不是 JSON", ""])
def test_judge_failure_stops_grading(content: str) -> None:
    """裁判没有给出有效判定时报错，不会当作通过或不通过；被测系统报错时不调用裁判。"""
    grader = judge("ok", JudgeService(content).client, "judge-1", "{outputs}")
    with pytest.raises(EvaluationError, match="位置 0"):
        scores(grader, Answer(output={}))
    assert scores(grader, Answer(error={"code": "internal"})) == {}


def test_human_marks_are_read_from_a_file(tmp_path: Path) -> None:
    """人工判分按位置读取；没有判分的位置不给出判定，重复或格式错误时报错。"""
    path = tmp_path / "marks.jsonl"
    assert scores(RecordedGrader("human", "1", path), Answer()) == {}
    path.write_text('{"slot": 0, "passed": false, "by": "r1", "note": "缺少时间"}\n', "utf-8")
    assert scores(RecordedGrader("human", "1", path), Answer()) == {"passed": False}
    for content in ('{"slot": 0, "passed": true, "by": "r1"}\n' * 2, '{"slot": 0}\n'):
        path.write_text(content, "utf-8")
        with pytest.raises(EvaluationError):
            scores(RecordedGrader("human", "1", path), Answer())
