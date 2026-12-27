"""证据目录：计划、每次执行的记录、回答与报告。目录即一次评测的全部依据。

<目录>/plan.json          冻结的计划
<目录>/trials/<位置>.json  执行记录，不含业务正文
<目录>/answers/<位置>.json 被测系统的回答，含业务正文
<目录>/report.json        判分后的全部记录与结论
"""

from pathlib import Path

from agentweft_eval.errors import EvaluationError
from agentweft_eval.files import load, read_model, store, write_model
from agentweft_eval.plan import Plan, Slot
from agentweft_eval.trials import Answer, Trial


class Evidence:
    """一个证据目录。

    Attributes:
        root: 目录路径。
    """

    def __init__(self, root: Path) -> None:
        """绑定目录，不检查内容。

        Args:
            root: 目录路径。
        """
        self.root = root

    def freeze(self, plan: Plan) -> None:
        """保存计划。每个目录只能冻结一次。

        Args:
            plan: 评测计划。

        Raises:
            EvaluationError: 目录中已有计划。
        """
        if (self.root / "plan.json").exists():
            raise EvaluationError("plan_exists", "目录中已有冻结的计划，请使用新的目录")
        for name in ("trials", "answers"):
            (self.root / name).mkdir(mode=0o700, parents=True, exist_ok=True)
        write_model(self.root / "plan.json", plan)

    def plan(self) -> Plan:
        """读取计划。

        Returns:
            冻结的计划。
        """
        return read_model(self.root / "plan.json", Plan)

    def save(self, trial: Trial, answer: Answer | None) -> None:
        """保存一次执行。先写回答再写记录，中断时不会留下没有回答的记录。

        Args:
            trial: 执行记录。
            answer: 被测系统的回答；没有时为 None。
        """
        name = f"{trial.slot.slot:06d}.json"
        if answer is not None:
            reference = store(self.root, f"answers/{name}", answer)
            trial = trial.model_copy(update={"answer": reference})
        write_model(self.root / "trials" / name, trial)

    def trial(self, plan: Plan, slot: Slot) -> Trial:
        """读取一个位置的记录。

        Args:
            plan: 冻结的计划。
            slot: 位置。

        Returns:
            执行记录；还没有执行时状态为 `missing`。

        Raises:
            EvaluationError: 记录属于其他计划或其他位置。
        """
        path = self.root / "trials" / f"{slot.slot:06d}.json"
        if not path.exists():
            return Trial(plan_digest=plan.digest, slot=slot, status="missing")
        trial = read_model(path, Trial)
        if trial.plan_digest != plan.digest or trial.slot != slot:
            raise EvaluationError("trial_mismatch", f"位置 {slot.slot} 的记录不属于当前计划")
        return trial

    def answer(self, trial: Trial) -> Answer | None:
        """读取回答，并核对内容没有变化。

        Args:
            trial: 执行记录。

        Returns:
            回答；没有时为 None。
        """
        return load(self.root, trial.answer, Answer) if trial.answer else None
