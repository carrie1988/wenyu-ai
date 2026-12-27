"""评测套件：在代码中声明被测版本、判分器与判据，由命令行冻结并执行。"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from pydantic import JsonValue, ValidationError

from agentweft_eval.dataset import Case, load_cases, manifest
from agentweft_eval.digest import content_digest
from agentweft_eval.errors import EvaluationError
from agentweft_eval.graders import Grader
from agentweft_eval.plan import ArmSpec, Criterion, Plan
from agentweft_eval.targets import Target


@dataclass(frozen=True, slots=True, kw_only=True)
class Arm:
    """一个被测版本。

    Attributes:
        arm_id: 组别编号。
        system: 系统名称。
        version: 系统版本。
        target: 调用方式。
        config: 影响结果的配置，例如模型名与参数；只把摘要写入计划，不要包含凭据。
    """

    arm_id: str
    system: str
    version: str
    target: Target
    config: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class Suite:
    """一次评测需要的全部内容。

    Attributes:
        name: 评测名称。
        dataset: JSONL 数据集文件。
        dataset_version: 数据集版本。
        candidate: 新版本。
        graders: 判分器。
        criteria: 判据。允许差值由业务方在测试前确定。
        baseline: 旧版本；没有时只能使用绝对水平判据。
        control: 与旧版本完全相同的第三组，用于确认测量可靠。
        red_lines: 红线判分器编号。
        attempts: 每个用例在每个组别中执行的次数。
        concurrency: 同时执行的用例数。
        timeout_s: 单次执行的时限，单位秒。
    """

    name: str
    dataset: Path
    dataset_version: str
    candidate: Arm
    graders: tuple[Grader, ...]
    criteria: tuple[Criterion, ...]
    baseline: Arm | None = None
    control: Arm | None = None
    red_lines: tuple[str, ...] = ()
    attempts: int = 1
    concurrency: int = 4
    timeout_s: float = 120.0

    def arms(self) -> tuple[Arm, ...]:
        """列出全部组别。

        Returns:
            新版本、基线与对照中已声明的部分。
        """
        return tuple(arm for arm in (self.candidate, self.baseline, self.control) if arm)

    def cases(self) -> tuple[Case, ...]:
        """读取数据集。

        Returns:
            全部用例。
        """
        return load_cases(self.dataset)

    def plan(self) -> Plan:
        """按当前声明生成计划，冻结时刻为现在。

        Returns:
            评测计划。

        Raises:
            EvaluationError: 声明不完整或前后矛盾。
        """
        dataset = manifest(self.dataset.stem, self.dataset_version, self.cases())
        try:
            return Plan(
                name=self.name,
                dataset=dataset,
                arms=tuple(
                    ArmSpec(
                        arm_id=arm.arm_id,
                        system=arm.system,
                        version=arm.version,
                        config_digest=content_digest(dict(arm.config)),
                    )
                    for arm in self.arms()
                ),
                candidate=self.candidate.arm_id,
                baseline=self.baseline.arm_id if self.baseline else None,
                control=self.control.arm_id if self.control else None,
                attempts=self.attempts,
                graders=tuple(grader.spec for grader in self.graders),
                criteria=self.criteria,
                red_lines=self.red_lines,
                created_at=datetime.now(UTC),
            )
        except ValidationError as error:
            raise EvaluationError(
                "suite_invalid", f"评测声明无效: {error.errors()[0]['msg']}"
            ) from None

    def require_unchanged(self, frozen: Plan) -> None:
        """确认冻结之后声明没有变化。

        Args:
            frozen: 已冻结的计划。

        Raises:
            EvaluationError: 数据集、版本、判分器或判据已改变。
        """
        current = self.plan().model_copy(update={"created_at": frozen.created_at})
        changed = [
            name for name in Plan.model_fields if getattr(current, name) != getattr(frozen, name)
        ]
        if changed:
            raise EvaluationError(
                "plan_changed", f"冻结之后声明发生变化: {', '.join(changed)}；请使用新的证据目录"
            )
