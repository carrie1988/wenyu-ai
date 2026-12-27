"""评测工具的唯一异常类型。改编自 Harnessix evalkit，来源见仓库根目录 PROVENANCE.md。"""


class EvaluationError(Exception):
    """拒绝输入、核验失败或无法继续评测。

    说明中只包含编号与字段名，不包含被测系统返回的内容。

    Attributes:
        code: 稳定的错误码，小写蛇形，供脚本区分失败类别。
    """

    def __init__(self, code: str, message: str) -> None:
        """创建异常。

        Args:
            code: 稳定的错误码。
            message: 面向评测人员的说明。
        """
        super().__init__(message)
        self.code = code
