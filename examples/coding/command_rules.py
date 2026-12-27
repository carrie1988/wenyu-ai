"""“以后不再询问”的命令规则，由用户在客户端逐条确认。只看命令文本，判断不了就继续询问。

规则移植自 Harnessix（见 PROVENANCE.md）的 POSIX 部分。
"""

import shlex

# 出现即不免询问的字符：管道、串联、重定向、分组、变量、子命令与转义。
_COMPOUND = frozenset("|&;<>(){}$`\\\n\r")
# 不能保存为规则：删除、提权，以及能执行任意内容的程序。
_NEVER = frozenset(
    {"rm", "rmdir", "dd", "mkfs", "sudo", "su", "doas", "shutdown", "reboot"}
    | {"sh", "bash", "zsh", "dash", "env", "xargs", "eval", "exec", "source", "."}
)
# 可以直接执行一段代码的解释器。
_INTERPRETERS = frozenset({"python", "python3", "node", "ruby", "perl", "php", "deno", "bun"})
# 解释器直接执行一段代码的选项。
_INLINE_CODE = frozenset({"-c", "-e", "--eval", "-p", "--print", "-r"})
# 有子命令的工具，规则精确到子命令，例如 git status。
_WITH_SUBCOMMAND = frozenset(
    {"git", "npm", "pnpm", "yarn", "uv", "pip", "pip3", "cargo", "go", "dotnet", "poetry"}
    | {"docker", "kubectl", "conda", "gradle", "mvn", "make", "just"}
)
# 后面才是实际执行的程序，规则精确到该程序，例如 uv run pytest。
_RUNNERS = frozenset(
    {(tool, "run") for tool in ("uv", "npm", "pnpm", "yarn", "poetry")}
    | {(tool, "-m") for tool in ("python", "python3")}
)


def simple_words(command: str) -> tuple[str, ...]:
    """把一条简单命令拆成单词。

    Args:
        command: 命令文本。

    Returns:
        单词；命令由多部分组成、含有非 ASCII 字符或无法解析时为空。
    """
    if any(item in _COMPOUND or not (item.isprintable() and item.isascii()) for item in command):
        return ()
    try:
        return tuple(shlex.split(command))
    except ValueError:
        return ()


def rule_for(command: str) -> tuple[str, ...]:
    """得出可以保存的规则。

    Args:
        command: 用户刚批准的命令。

    Returns:
        命令前缀；只能逐次批准时为空。
    """
    words = simple_words(command)
    if not words or words[0] in _NEVER or "/" in words[0]:
        return ()
    if words[0] in _INTERPRETERS and _INLINE_CODE & set(words[1:3]):
        return ()
    if words[:2] in _RUNNERS:
        return words[:3] if len(words) > 2 and _plain(words[2]) else ()
    if words[0] in _WITH_SUBCOMMAND:
        return words[:2] if len(words) > 1 and _plain(words[1]) else ()
    return words[:1]


def _plain(word: str) -> bool:
    """判断一个单词是否为普通名称。

    Args:
        word: 单词。

    Returns:
        不是选项、路径或能执行任意内容的程序时为 True。
    """
    return not word.startswith("-") and "/" not in word and word not in _NEVER | _INTERPRETERS


def allowed(command: str, rules: list[list[str]]) -> bool:
    """判断命令是否符合已保存的规则。

    Args:
        command: 命令文本。
        rules: 已保存的命令前缀。

    Returns:
        是否可以不再询问。
    """
    rule = rule_for(command)
    return bool(rule) and list(rule) in rules
