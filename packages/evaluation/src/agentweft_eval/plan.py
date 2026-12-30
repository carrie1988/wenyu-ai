"""评测计划：在执行任何用例之前冻结，包括判据与允许差值。之后的证据都绑定它的摘要。

改编自 Harnessix evalkit，增加了判据、红线与对照关系，来源见仓库根目录 PROVENANCE.md。
"""

from enum import StrEnum
from typing import Self

from pydantic import AwareDatetime, Field, model_validator

from agentweft_eval.contracts import Contract, Digest, Identifier, ShortText
from agentweft_eval.dataset import DatasetManifest
from agentweft_eval.digest import content_digest


# 一个被测版本。
class ArmSpec(Contract):
    # 组别编号，在计划内唯一。
    arm_id: Identifier
    # 系统名称。
    system: Identifier
    # 系统版本，例如应用发布编号。
    version: ShortText
    # 影响结果的配置的摘要，例如模型、参数与下游绑定。
    config_digest: Digest


# 判分器身份。
class GraderSpec(Contract):
    # 判分器编号，在计划内唯一。
    grader_id: Identifier
    # 判分器版本。规则、提示词或裁判模型变化时必须改变。
    version: ShortText


# 判据比较的内容。
class Metric(StrEnum):
    # 判分器判定通过的比例，越高越好。
    PASS_RATE = "pass_rate"  # noqa: S105 不是密码
    # 判分器给出的 0 到 1 之间的分数，越高越好。
    SCORE = "score"
    # 端到端耗时的分位数，单位毫秒，越低越好。
    LATENCY_MS = "latency_ms"
    # 每次执行的平均令牌用量，越低越好。
    TOKENS = "tokens"


# 一条判据。`margin` 与 `limit` 至少填写一项，都填写时必须同时满足。
class Criterion(Contract):
    # 判据名称，在计划内唯一。
    name: Identifier
    # 比较的内容。
    metric: Metric
    # 判分器编号；`pass_rate` 与 `score` 必填。
    grader_id: Identifier | None = None
    # 分数名称；`score` 必填。
    score_name: Identifier | None = None
    # 分位数，例如 0.95；`latency_ms` 必填。
    quantile: float | None = Field(default=None, gt=0, lt=1)
    # 相对基线最多允许变差多少，单位与内容相同；0.02 表示 2 个百分点。由业务方在测试前确定。
    margin: float | None = Field(default=None, ge=0)
    # 新版本必须达到的绝对水平：越高越好的内容是下限，越低越好的内容是上限。
    limit: float | None = None
    # 只计算带有这个标签的用例，例如只对应当作答的题计算检索分数；None 表示全部用例。
    label: Identifier | None = None

    @model_validator(mode="after")
    def _is_complete(self) -> Self:
        """检查各内容需要的字段都已填写。

        Returns:
            自身。

        Raises:
            ValueError: 缺少字段。
        """
        graded = self.metric in (Metric.PASS_RATE, Metric.SCORE)
        if graded != (self.grader_id is not None):
            raise ValueError("grader_id 在 metric 为 pass_rate 或 score 时必填，其他时候不能填写")
        if (self.metric is Metric.SCORE) != (self.score_name is not None):
            raise ValueError("score_name 在 metric 为 score 时必填，其他时候不能填写")
        if (self.metric is Metric.LATENCY_MS) != (self.quantile is not None):
            raise ValueError("quantile 在 metric 为 latency_ms 时必填，其他时候不能填写")
        if self.margin is None and self.limit is None:
            raise ValueError("margin（最多比基线差多少）与 limit（必须达到的水平）至少填写一项")
        return self


# 一次执行在计划中的位置。
class Slot(Contract):
    # 位置编号，从 0 开始。
    slot: int
    # 组别编号。
    arm_id: Identifier
    # 用例编号。
    item_id: Identifier
    # 重复序号，从 0 开始。
    attempt: int


# 冻结的评测计划。
class Plan(Contract):
    # 评测名称。
    name: Identifier
    # 数据集清单。
    dataset: DatasetManifest
    # 全部组别。
    arms: tuple[ArmSpec, ...] = Field(min_length=1, max_length=3)
    # 被评判的组别。
    candidate: Identifier
    # 对照组别；None 表示没有旧版本，只能使用绝对水平判据。
    baseline: Identifier | None = None
    # 与基线完全相同的第三组，用来确认测量本身可靠；None 表示不做。
    control: Identifier | None = None
    # 每个用例在每个组别中执行的次数。
    attempts: int = Field(ge=1, le=16)
    # 全部判分器。
    graders: tuple[GraderSpec, ...] = Field(min_length=1, max_length=16)
    # 全部判据，全部满足才算通过。
    criteria: tuple[Criterion, ...] = Field(min_length=1, max_length=32)
    # 红线判分器。新版本出现一次不通过，整个评测就不通过。
    red_lines: tuple[Identifier, ...] = ()
    # 冻结时刻，必须早于全部执行。
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _ids_are_unique(self) -> Self:
        """检查编号没有重复。

        Returns:
            自身。

        Raises:
            ValueError: 组别、判分器或判据的编号重复。
        """
        graders = [grader.grader_id for grader in self.graders]
        names = [criterion.name for criterion in self.criteria]
        if any(len(set(group)) != len(group) for group in (self._arm_ids(), graders, names)):
            raise ValueError("组别、判分器或判据的编号重复")
        return self

    @model_validator(mode="after")
    def _references_resolve(self) -> Self:
        """检查引用的组别与判分器都存在。

        Returns:
            自身。

        Raises:
            ValueError: 引用不存在，或缺少基线。
        """
        roles = {self.candidate, self.baseline, self.control} - {None}
        if roles != set(self._arm_ids()):
            raise ValueError("每个组别必须恰好是新版本、基线或对照之一")
        used = {criterion.grader_id for criterion in self.criteria} - {None} | {*self.red_lines}
        if not used <= {grader.grader_id for grader in self.graders}:
            raise ValueError("判据或红线引用了不存在的判分器")
        needs_baseline = any(criterion.margin is not None for criterion in self.criteria)
        if self.baseline is None and (needs_baseline or self.control is not None):
            raise ValueError("使用允许差值或对照组时必须有基线")
        return self

    @model_validator(mode="after")
    def _labels_exist(self) -> Self:
        """检查判据的标签在数据集中存在。

        Returns:
            自身。

        Raises:
            ValueError: 没有任何用例带有该标签，通常是写错了。
        """
        unknown = {str(item.label) for item in self.criteria if not self.covered(item)}
        if unknown:
            raise ValueError(f"没有用例带有判据使用的标签: {', '.join(sorted(unknown))}")
        return self

    def covered(self, criterion: Criterion) -> frozenset[str]:
        """列出一条判据计算的用例。

        Args:
            criterion: 判据。

        Returns:
            用例编号。
        """
        return frozenset(
            item.item_id
            for item in self.dataset.items
            if criterion.label is None or criterion.label in item.labels
        )

    def _arm_ids(self) -> list[str]:
        """列出组别编号。

        Returns:
            编号，保持声明顺序。
        """
        return [arm.arm_id for arm in self.arms]

    @property
    def digest(self) -> str:
        """计划摘要。全部证据都记录它。"""
        return content_digest(self)

    def slots(self) -> tuple[Slot, ...]:
        """列出需要执行的全部位置。缺少任何一个都不能得出“通过”。

        同一用例的各组别相邻，并轮换先后，使环境波动对各组影响相同。

        Returns:
            按执行顺序排列的位置。
        """
        ids = self._arm_ids()
        order = [
            (ids[(turn + number + attempt) % len(ids)], item.item_id, attempt)
            for number, item in enumerate(self.dataset.items)
            for attempt in range(self.attempts)
            for turn in range(len(ids))
        ]
        return tuple(
            Slot(slot=slot, arm_id=arm, item_id=item, attempt=attempt)
            for slot, (arm, item, attempt) in enumerate(order)
        )
