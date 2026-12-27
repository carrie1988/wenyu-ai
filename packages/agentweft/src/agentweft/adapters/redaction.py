"""遮盖日志中的凭据，包括其常见编码形式。

编码规则取自 Harnessix `secrets/redaction.py`，来源记录见仓库根目录的 PROVENANCE.md。
原实现逐字节匹配，64 KB 文本约需 65 毫秒；这里改为一次编译的正则表达式，只处理完整文本。
"""

import base64
import json
import re
import shlex
from collections.abc import Iterable
from urllib.parse import quote

# 替换凭据的占位符。
MARKER = "[REDACTED]"
# 可遮盖值的最小长度。更短的值会误伤普通文字，因此拒绝登记。
MIN_LENGTH = 4


def encoded_forms(value: str) -> set[str]:
    """列出一个值在输出中常见的编码形式。

    Args:
        value: 凭据。

    Returns:
        原文，以及 Base64、十六进制、百分号、JSON 与 shell 转义形式。
    """
    raw = value.encode()
    standard, urlsafe = base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode()
    percent = quote(value, safe="")
    return {
        value,
        standard,
        standard.rstrip("="),
        urlsafe,
        urlsafe.rstrip("="),
        raw.hex(),
        raw.hex().upper(),
        percent,
        percent.lower(),
        json.dumps(value, ensure_ascii=False)[1:-1],
        json.dumps(value)[1:-1],
        shlex.quote(value),
    }


class Redactor:
    """把已登记的凭据替换成占位符。创建后不可变，可以跨线程使用。"""

    def __init__(self, secrets: Iterable[str]) -> None:
        """登记凭据。

        Args:
            secrets: 凭据列表。

        Raises:
            ValueError: 有凭据过短，无法安全遮盖。
        """
        forms: set[str] = set()
        for secret in secrets:
            if len(secret) < MIN_LENGTH:
                raise ValueError(f"凭据短于 {MIN_LENGTH} 个字符，无法安全遮盖")
            forms |= encoded_forms(secret)
        # 优先匹配最长的形式，避免只遮盖一部分。
        longest_first = sorted(forms, key=len, reverse=True)
        self._pattern = re.compile("|".join(map(re.escape, longest_first))) if forms else None

    def __call__(self, text: str) -> str:
        """遮盖文本中的凭据。

        Args:
            text: 原文。

        Returns:
            遮盖后的文本；没有登记凭据时原样返回。
        """
        return self._pattern.sub(MARKER, text) if self._pattern else text
