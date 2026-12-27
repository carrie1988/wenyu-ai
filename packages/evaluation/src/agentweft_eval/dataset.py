"""数据集：一行一个用例的 JSONL 文件，以及冻结到计划中的清单。

清单只保存编号、标签与摘要，不含正文；正文变化后摘要不同，不能再用于同一计划。
清单格式改编自 Harnessix evalkit，来源见仓库根目录 PROVENANCE.md。
"""

from pathlib import Path
from typing import Self

from pydantic import Field, JsonValue, ValidationError, model_validator

from agentweft_eval.contracts import Contract, Digest, Identifier
from agentweft_eval.digest import content_digest
from agentweft_eval.errors import EvaluationError
from agentweft_eval.files import read_bytes


# 一个用例。
class Case(Contract):
    # 用例编号，在数据集内唯一。
    item_id: Identifier
    # 被测系统的输入。
    input: JsonValue
    # 期望结果，格式由判分器约定；没有标注时省略。
    expected: JsonValue = None
    # 分类标签，报告按它分组，例如 `source:feedback`。
    labels: tuple[Identifier, ...] = Field(default=(), max_length=32)


# 清单中的一项。
class DatasetItem(Contract):
    # 用例编号。
    item_id: Identifier
    # 用例全部内容的摘要，包括期望结果。
    digest: Digest
    # 分类标签，报告按它分组。
    labels: tuple[Identifier, ...] = ()


# 数据集清单，随计划一起冻结。
class DatasetManifest(Contract):
    # 数据集名称。
    name: Identifier
    # 数据集版本。
    version: Identifier
    # 全部用例，顺序决定执行顺序。
    items: tuple[DatasetItem, ...] = Field(min_length=1, max_length=10_000)

    @model_validator(mode="after")
    def _items_are_unique(self) -> Self:
        """检查用例编号没有重复。

        Returns:
            自身。

        Raises:
            ValueError: 编号重复。
        """
        if len({item.item_id for item in self.items}) != len(self.items):
            raise ValueError("用例编号重复")
        return self


def load_cases(path: Path) -> tuple[Case, ...]:
    """读取数据集文件。空行忽略。

    Args:
        path: JSONL 文件。

    Returns:
        全部用例，保持文件中的顺序。

    Raises:
        EvaluationError: 某一行格式不正确。
    """
    cases = []
    for number, line in enumerate(read_bytes(path).splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(Case.model_validate_json(line))
        except ValidationError as error:
            place = ".".join(map(str, error.errors()[0]["loc"])) or "整行"
            raise EvaluationError(
                "dataset_invalid", f"{path.name} 第 {number} 行无效: {place}"
            ) from None
    return tuple(cases)


def manifest(name: str, version: str, cases: tuple[Case, ...]) -> DatasetManifest:
    """生成数据集清单。

    Args:
        name: 数据集名称。
        version: 数据集版本。
        cases: 全部用例。

    Returns:
        清单。

    Raises:
        EvaluationError: 没有用例，或编号重复。
    """
    items = tuple(
        DatasetItem(item_id=case.item_id, digest=content_digest(case), labels=case.labels)
        for case in cases
    )
    try:
        return DatasetManifest(name=name, version=version, items=items)
    except ValidationError as error:
        raise EvaluationError(
            "dataset_invalid", f"数据集无效: {error.errors()[0]['msg']}"
        ) from None
