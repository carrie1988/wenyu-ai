"""AgentWeft 应用的离线评测。线上进程不得导入本包。

流程：声明 `Suite` → 冻结计划 → 执行 → 判分 → 得出通过、不通过或待验证。
"""

from agentweft_eval.dataset import Case
from agentweft_eval.errors import EvaluationError
from agentweft_eval.graders import (
    Grader,
    RecordedGrader,
    RuleGrader,
    SetGrader,
    cites_only,
    matches,
)
from agentweft_eval.inprocess import BenchTarget
from agentweft_eval.openevals_grader import OpenEvalsGrader, judge
from agentweft_eval.plan import Criterion, GraderSpec, Metric, Slot
from agentweft_eval.ranking import average_precision, ndcg, reciprocal_rank
from agentweft_eval.suite import Arm, Suite
from agentweft_eval.targets import AgentWeftTarget, HttpTarget, Target, Unreachable
from agentweft_eval.tracing import StepRecorder
from agentweft_eval.trajectory import Call, trajectory
from agentweft_eval.trials import Answer, Response, Score, Step, Usage

__all__ = [
    "AgentWeftTarget",
    "Answer",
    "Arm",
    "BenchTarget",
    "Call",
    "Case",
    "Criterion",
    "EvaluationError",
    "Grader",
    "GraderSpec",
    "HttpTarget",
    "Metric",
    "OpenEvalsGrader",
    "RecordedGrader",
    "Response",
    "RuleGrader",
    "Score",
    "SetGrader",
    "Slot",
    "Step",
    "StepRecorder",
    "Suite",
    "Target",
    "Unreachable",
    "Usage",
    "average_precision",
    "cites_only",
    "judge",
    "matches",
    "ndcg",
    "reciprocal_rank",
    "trajectory",
]
