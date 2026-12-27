"""换模型之前的评测：新模型的回答质量不能变差，也不能引用不存在的资料。

使用进程内的下游模拟器，不需要启动任何服务：
    python -m agentweft_eval freeze examples.notices.evaluation.suite:SUITE 证据目录
    python -m agentweft_eval run examples.notices.evaluation.suite:SUITE 证据目录
    python -m agentweft_eval report examples.notices.evaluation.suite:SUITE 证据目录
"""

from pathlib import Path

import httpx2
from openai import AsyncOpenAI
from openevals.trajectory import create_async_trajectory_match_evaluator

from agentweft.adapters.openai_compatible import OpenAICompatibleModel
from agentweft.kernel.publication import load_instances
from agentweft.testing import Users
from agentweft_eval import (
    Answer,
    Arm,
    BenchTarget,
    Case,
    Criterion,
    Metric,
    OpenEvalsGrader,
    RuleGrader,
    SetGrader,
    Suite,
)
from downstream_sim.app import ARTICLES, create_app
from examples.notices.platform import USERS, build_platform

# 示例目录。
_HERE = Path(__file__).resolve().parent
# 资料库中真实存在的文章编号。
_KNOWN = {article["id"] for article in ARTICLES}


def _arm(arm_id: str, model: str) -> Arm:
    """声明一个使用指定模型的版本。

    Args:
        arm_id: 组别编号。
        model: 模型名。

    Returns:
        被测版本。
    """
    transport = httpx2.ASGITransport(app=create_app())
    downstream = httpx2.AsyncClient(transport=transport, base_url="http://downstream")
    models = AsyncOpenAI(base_url="http://downstream/v1", api_key="local", http_client=downstream)
    platform = build_platform(downstream, OpenAICompatibleModel(models))
    entries = load_instances(platform.catalog, _HERE.parent / "instances.toml")
    for entry in entries:
        entry.config["models"]["writer"]["model"] = model
    return Arm(
        arm_id=arm_id,
        system="notice-ask",
        version=platform.catalog.version,
        target=BenchTarget(platform, entries, "notice-ask", Users(USERS).principal("alice")),
        config={"model": model},
    )


def _cites_known_articles(case: Case, answer: Answer) -> bool | None:
    """业务自己的规则：引用的编号必须真实存在。

    Args:
        case: 用例，本规则不需要。
        answer: 被测系统的回答。

    Returns:
        是否全部存在；没有业务结果时不能判定。
    """
    if not isinstance(answer.output, dict):
        return None
    sources = answer.output["sources"]
    return isinstance(sources, list) and _KNOWN.issuperset(map(str, sources))


# 与标注的参考轨迹比较：调用、参数与顺序都相同。
_SAME_STEPS = create_async_trajectory_match_evaluator(trajectory_match_mode="strict")

# 评测声明。示例数据只有 24 个用例，所以允许差值取得很宽；真实项目由业务方在测试前确定。
SUITE = Suite(
    name="notice-ask-model",
    dataset=_HERE / "questions.jsonl",
    dataset_version="1",
    candidate=_arm("candidate", "sim-writer-2"),
    baseline=_arm("baseline", "sim-writer"),
    control=_arm("control", "sim-writer"),
    graders=(
        SetGrader("sources", "1", "output.sources", recall=1.0, precision=1.0),
        RuleGrader("real-sources", "1", _cites_known_articles),
        OpenEvalsGrader("search-steps", "1", _SAME_STEPS, subject="steps"),
    ),
    criteria=(
        Criterion(name="sources", metric=Metric.PASS_RATE, grader_id="sources", margin=0.15),
        Criterion(name="tokens", metric=Metric.TOKENS, margin=20),
    ),
    red_lines=("real-sources",),
    attempts=2,
)
