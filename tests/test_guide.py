"""开发指南中的代码可以直接复制运行。改动框架后指南失效时，这里会失败。"""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

# 开发指南。
GUIDE = Path(__file__).resolve().parents[1] / "docs" / "05-应用开发指南.md"
# 代码块的语言与内容。
_BLOCK = re.compile(r"^```(\w+)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
# 完整文件的第一行是文件名。
_FILE = re.compile(r"# (\S+\.(?:py|toml))\n")


def _run(directory: Path, *arguments: str) -> tuple[int, str]:
    """在应用目录中执行一条命令。

    Args:
        directory: 应用目录。
        arguments: Python 模块与参数。

    Returns:
        退出码与输出。
    """
    done = subprocess.run(
        [sys.executable, "-m", *arguments],
        cwd=directory,
        # 测试进程的并行设置不能传给应用自己的测试。
        env={name: value for name, value in os.environ.items() if "PYTEST" not in name},
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode, done.stdout + done.stderr


def test_guide_application_runs_as_written(tmp_path: Path) -> None:
    """按文件名提取出的应用能通过配置核对，它自己的测试也全部通过。"""
    files = {"library/__init__.py": ""}
    for language, text in _BLOCK.findall(GUIDE.read_text("utf-8")):
        if language == "python":
            ast.parse(text.replace("await ", ""))
        if found := _FILE.match(text):
            files[found[1]] = text
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, "utf-8")
    check = ("agentweft", "check", "library.platform:platform", "library/instances.toml")
    assert _run(tmp_path, *check) == (0, "3 个应用实例的绑定完整\n")
    code, output = _run(tmp_path, "pytest")
    assert (code, "3 passed" in output) == (0, True), output
