"""用严格类型检查验证公开契约：正确用法通过，错误用法在写代码时就被拒绝。"""

import re
import subprocess
import sys
from pathlib import Path

# 仓库根目录。
ROOT = Path(__file__).resolve().parents[1]
# 示例所在目录。
SAMPLES = ROOT / "tests" / "typing"


def test_contracts_accept_correct_use_and_reject_misuse() -> None:
    """报错的行与标记的行完全一致，既不漏报也不误报。"""
    checked = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", "tests/typing/misuse.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    reported = {
        (Path(name).name, int(line), code)
        for name, line, code in re.findall(
            r"^(\S+):(\d+): error: .*\[([\w-]+)\]$", checked.stdout, re.M
        )
    }
    source = (SAMPLES / "misuse.py").read_text(encoding="utf-8").splitlines()
    expected = {
        ("misuse.py", number, match[1])
        for number, text in enumerate(source, 1)
        if (match := re.search(r"# 错误: ([\w-]+)$", text))
    }
    assert expected
    assert reported == expected, checked.stdout
