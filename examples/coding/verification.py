"""完成证据：最后一次修改之后是否执行过检查，结果如何。只看实际执行过的命令，不采信模型的说法。

规则移植自 Harnessix（见 PROVENANCE.md）：一条检查失败后，只有同一条命令重新执行并通过才算解决；
只读取或搜索内容的命令不算检查。在此之外还排除了会掩盖失败的写法，例如 `pytest; echo $?`。
"""

import shlex
from collections.abc import Iterator, Sequence

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

from examples.coding.contracts import Command, Verification
from examples.coding.editing import EDIT_FILES
from examples.coding.supervision import exit_code_of

# 执行命令的工具，值为是否在沙箱内执行。
_COMMAND_TOOLS = {"execute": True, "run_on_host": False}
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


def executed(messages: Sequence[AnyMessage]) -> Iterator[Command | None]:
    """按顺序列出已有结果的命令与成功的文件修改。

    Args:
        messages: 本轮的消息。

    Yields:
        命令；None 表示一次文件修改。
    """
    results = {item.tool_call_id: item for item in messages if isinstance(item, ToolMessage)}
    for message in messages:
        for call in message.tool_calls if isinstance(message, AIMessage) else ():
            result = results.get(str(call["id"]))
            if result is None:
                continue
            if call["name"] == EDIT_FILES and result.status == "success":
                yield None
            elif call["name"] in _COMMAND_TOOLS:
                yield Command(
                    command=str(call["args"].get("command", "")),
                    exit_code=exit_code_of(result),
                    sandboxed=_COMMAND_TOOLS[call["name"]],
                )


def verify(messages: Sequence[AnyMessage], *, changed: bool) -> Verification:
    """得出完成证据。

    Args:
        messages: 本轮的消息。
        changed: 工作区的内容是否有变化，包括由命令造成的变化。

    Returns:
        完成证据。
    """
    edited = False
    checks: dict[str, bool] = {}
    for command in executed(messages):
        if command is None:
            edited = True
            checks.clear()
        elif command.exit_code == 0 and hides_failure(command.command):
            continue
        elif not is_reading(command.command) and command.exit_code is not None:
            checks.pop(command.command, None)
            checks[command.command] = command.exit_code == 0
    if not edited:
        # 只由命令造成的修改无法确定发生在哪条命令之后，因此不能认定检查有效。
        return Verification(status="unverified" if changed else "no_changes")
    if not checks:
        return Verification(status="unverified")
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        return Verification(status="failed", check=failed[-1])
    return Verification(status="passed", check=list(checks)[-1])
