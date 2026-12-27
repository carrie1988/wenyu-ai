"""完成证据：最后一次修改之后是否执行过检查，结果如何。只看实际执行过的命令，不采信模型的说法。

规则移植自 Harnessix（见 PROVENANCE.md）：一条检查失败后，只有同一条命令重新执行并通过才算解决；
只读取或搜索内容的命令不算检查。在此之外还排除了会掩盖失败的写法，例如 `pytest; echo $?`。
"""

import shlex
from collections.abc import Sequence
from pathlib import Path

from examples.coding.contracts import Command, Verification
from examples.coding.editing import EDIT_FILES
from examples.coding.supervision import Record
from examples.coding.tools import RUN_ON_HOST

# 修改文件的工具，前三个由 dcode 提供。
EDITING = frozenset({"write_file", "edit_file", "delete", EDIT_FILES})
# 执行命令的工具，值为是否在沙箱内执行。
_COMMAND_TOOLS = {"execute": True, RUN_ON_HOST: False}
# 只读取或搜索内容的程序。
_READING = frozenset(
    {"cat", "head", "tail", "less", "ls", "tree", "pwd", "wc", "stat", "file", "du", "which"}
    | {"grep", "egrep", "fgrep", "rg", "ag", "find", "echo", "diff", "sort", "uniq", "cut"}
)
# 总是成功的程序。放在检查之后时，整条命令的退出码不再反映检查的结果。
_ALWAYS_SUCCEED = _READING | {"true", ":", "printf"}
# 只读的 Git 子命令。
_GIT_READING = frozenset({"status", "diff", "log", "show", "rev-parse", "ls-files", "blame"})


def is_reading(command: str) -> bool:
    """判断一条命令是否只读取或搜索内容。无法判断时当作不是。

    Args:
        command: 命令文本。

    Returns:
        管道中的每个程序都只读时为 True；含有串联、重定向或变量时为 False。
    """
    words = _words(command)
    segments: list[list[str]] = [[]]
    for word in words:
        if word == "|":
            segments.append([])
        elif set(word) <= set("();<>|&") or "$" in word or "`" in word:
            return False
        else:
            segments[-1].append(word)
    return "\n" not in command and all(map(_reads_only, segments))


def hides_failure(command: str) -> bool:
    """判断退出码是否可能掩盖了失败，例如 `pytest; echo $?` 与 `pytest || true`。

    Args:
        command: 命令文本。

    Returns:
        前面还有其他命令，而最后一条总是成功时为 True。
    """
    last: list[str] = []
    preceded = False
    for word in _words(command.replace("\n", " ; ")):
        if word == "||" or (set(word) <= set("();") and ";" in word):
            last, preceded = [], True
        else:
            last.append(word)
    return preceded and bool(last) and last[0] in _ALWAYS_SUCCEED


def _words(command: str) -> list[str]:
    """把命令拆成词，控制符单独成词。

    Args:
        command: 命令文本。

    Returns:
        全部词；引号没有闭合等无法解析的情况为空。
    """
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return []


def _reads_only(words: Sequence[str]) -> bool:
    """判断管道中的一段是否只读。

    Args:
        words: 程序与参数。

    Returns:
        是否只读。
    """
    if not words:
        return False
    if words[0] == "git":
        return len(words) > 1 and words[1] in _GIT_READING
    return words[0] in _READING


def commands(records: Sequence[Record]) -> list[Command]:
    """列出执行过的命令。

    Args:
        records: 有副作用的调用。

    Returns:
        命令，顺序不变。
    """
    return [
        Command(command=item.command, exit_code=item.exit_code, sandboxed=_COMMAND_TOOLS[item.tool])
        for item in records
        if item.tool in _COMMAND_TOOLS
    ]


def verify(records: Sequence[Record], root: Path, *, changed: bool) -> Verification:
    """得出完成证据。

    Args:
        records: 有副作用的调用，按开始时间排列。
        root: 工作区。对其他位置的修改不需要检查，例如更新用户的长期记忆。
        changed: 工作区的内容是否有变化，包括由命令造成的变化。

    Returns:
        完成证据。
    """
    # 结果不明的修改也可能已经生效；与检查同时进行的修改，检查未必看到。
    edits = [
        item.finished or item.started
        for item in records
        if item.tool in EDITING
        and item.succeeded is not False
        and (root / item.path).is_relative_to(root)
    ]
    if not edits:
        # 只由命令造成的修改无法确定发生在哪条命令之后，因此不能认定检查有效。
        return Verification(status="unverified" if changed else "no_changes")
    checks: dict[str, bool] = {}
    for item in records:
        if item.started > max(edits) and _is_check(item):
            checks.pop(item.command, None)
            checks[item.command] = item.exit_code == 0
    if not checks:
        return Verification(status="unverified")
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        return Verification(status="failed", check=failed[-1])
    return Verification(status="passed", check=list(checks)[-1])


def _is_check(record: Record) -> bool:
    """判断一次调用能否作为检查。

    Args:
        record: 有副作用的调用。

    Returns:
        执行了命令、有明确的结果，不是只读取内容，也没有掩盖失败时为 True。
    """
    if record.tool not in _COMMAND_TOOLS or record.exit_code is None or is_reading(record.command):
        return False
    return record.exit_code != 0 or not hides_failure(record.command)
