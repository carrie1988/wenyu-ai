"""各份评测证据共用的基类与字段格式。改编自 Harnessix evalkit，来源见 PROVENANCE.md。"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

# 内容摘要，由 `agentweft_eval.digest` 生成。
Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
# 编号与名称：以字母或数字开头，只能包含字母、数字与 `._:/@+-`，最长 200 个字符。
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")]
# 短文本，例如版本号。
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=256)]


# 全部评测证据的基类。不允许未声明的字段，不做类型转换，创建后不能修改。
class Contract(BaseModel):
    # 拒绝无穷大与 NaN，避免写入后不能再读回。
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
