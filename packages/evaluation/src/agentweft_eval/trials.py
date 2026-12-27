"""一次执行的记录：被测系统的回答、用量、状态与分数。

改编自 Harnessix evalkit，来源见仓库根目录 PROVENANCE.md。
"""

from dataclasses import dataclass, field
from typing import Literal, Self

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from agentweft_eval.contracts import Contract, Digest, Identifier, ShortText
from agentweft_eval.files import FileRef
from agentweft_eval.plan import Slot


# 模型用量。没有报告的数值为 None，不能当作 0。
class Usage(Contract):
    # 输入令牌。
    input_tokens: int | None = Field(default=None, ge=0)
    # 输出令牌。
    output_tokens: int | None = Field(default=None, ge=0)

    @property
    def total(self) -> int | None:
        """合计令牌；任意一项未知时为 None。"""
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens


# 执行过程中的一个步骤，由链路片段转换得到。
class Step(Contract):
    # 步骤类型，与链路中的操作类型相同，例如 `tool`、`model`、`propose`。
    kind: ShortText
    # 工具、模型角色或写动作的名称。
    name: ShortText
    # 结果：`ok` 或错误码。
    outcome: ShortText
    # 耗时，单位毫秒。
    duration_ms: float = Field(ge=0)
    # 工具参数，含业务正文，不来自链路；None 表示没有采集，或调用在到达实现之前已被拒绝。
    arguments: JsonValue = None


# 被测系统的回答。包含业务正文，只保存在证据目录中。
class Answer(Contract):
    # 业务结果；失败时为 None。
    output: JsonValue = None
    # 错误正文，含错误码；成功时为 None。
    error: JsonValue = None
    # 按开始时间排列的步骤；None 表示没有采集，不能当作没有调用工具。
    steps: tuple[Step, ...] | None = None

    def calls(self) -> list[Step]:
        """列出工具调用与写动作，不含模型调用与流程节点。

        Returns:
            按开始时间排列的调用；没有采集步骤时为空，需要区分时先检查 `steps`。
        """
        return [step for step in self.steps or () if step.kind in ("tool", "propose")]


# 执行状态：`completed` 为得到业务结果；`system_error` 为被测系统报错；`timeout` 为超过时限；
# `infra_error` 为没有连上被测系统，责任不在被测系统；`missing` 为没有执行。
Status = Literal["completed", "system_error", "timeout", "infra_error", "missing"]


@dataclass(frozen=True, slots=True)
class Response:
    """被测系统对一个用例的响应。

    Attributes:
        status: 执行状态，只能是 `completed` 或 `system_error`。
        answer: 回答。
        usage: 模型用量。
        trace_id: 链路编号；没有时为 None。
    """

    status: Status
    answer: Answer
    usage: Usage = field(default_factory=Usage)
    trace_id: str | None = None


# 判分器给出的一个分数。
class Score(Contract):
    # 判分器编号。
    grader_id: Identifier
    # 分数名称；`passed` 为该判分器的通过判定。
    name: Identifier
    # 布尔值为判定，数值为 0 到 1 之间的分数。
    value: bool | float
    # 判定依据的简短说明，不含业务正文。
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _is_normalized(self) -> Self:
        """检查数值在 0 到 1 之间，通过判定是布尔值。

        Returns:
            自身。

        Raises:
            ValueError: 不符合要求。
        """
        if (self.name == PASSED) != isinstance(self.value, bool):
            raise ValueError("只有通过判定使用布尔值")
        if not 0 <= self.value <= 1:
            raise ValueError("分数必须在 0 到 1 之间")
        return self


# 通过判定的分数名称。
PASSED = "passed"


# 一次执行的记录。
class Trial(Contract):
    # 所属计划的摘要。
    plan_digest: Digest
    # 在计划中的位置。
    slot: Slot
    # 执行状态。
    status: Status
    # 开始时刻；没有执行时为 None。
    started_at: AwareDatetime | None = None
    # 端到端耗时，单位毫秒；没有执行时为 None。
    duration_ms: float | None = Field(default=None, ge=0)
    # 模型用量。
    usage: Usage = Usage()
    # 被测系统的链路编号，用于查看详细过程。
    trace_id: ShortText | None = None
    # 回答所在的文件；没有回答时为 None。
    answer: FileRef | None = None
    # 判分结果。
    scores: tuple[Score, ...] = ()

    @model_validator(mode="after")
    def _is_consistent(self) -> Self:
        """检查分数不重复，没有执行的位置不带证据。

        Returns:
            自身。

        Raises:
            ValueError: 不符合要求。
        """
        if len({(score.grader_id, score.name) for score in self.scores}) != len(self.scores):
            raise ValueError("同一判分器的同名分数重复")
        if self.status == "missing" and (self.scores or self.answer or self.started_at):
            raise ValueError("没有执行的位置不能携带证据")
        return self

    def score(self, grader_id: str, name: str = PASSED) -> bool | float | None:
        """读取一个分数。

        Args:
            grader_id: 判分器编号。
            name: 分数名称，默认为通过判定。

        Returns:
            分数；没有给出时为 None。
        """
        return next(
            (
                score.value
                for score in self.scores
                if score.grader_id == grader_id and score.name == name
            ),
            None,
        )

    def passed(self, grader_id: str) -> bool | None:
        """按一个判分器判定本次执行。

        被测系统报错或超时、又没有判定时记为不通过，责任在被测系统。

        Args:
            grader_id: 判分器编号。

        Returns:
            是否通过；没有执行、没有连上，或正常结束却没有判定时为 None，不能计入比较。
        """
        if self.status in ("infra_error", "missing"):
            return None
        verdict = self.score(grader_id)
        if verdict is None:
            return None if self.status == "completed" else False
        return bool(verdict)
