"""把任务事件与报告显示在终端上。"""

import difflib
import json
from collections.abc import Mapping
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.syntax import Syntax

# 完成证据的说明。
_VERIFICATION = {
    "no_changes": "没有修改文件",
    "unverified": "[yellow]最后一次修改之后没有执行检查，请自行确认[/yellow]",
    "passed": "[green]检查通过[/green]",
    "failed": "[red]检查没有通过[/red]",
}
# 工具在界面上的名称，没有列出的直接显示工具名。
_TITLES = {
    "execute": "执行",
    "run_on_host": "在沙箱外执行",
    "edit_files": "修改文件",
    "write_file": "写入文件",
    "edit_file": "修改文件",
    "delete": "删除",
    "task": "委派子 Agent",
    "fetch_url": "读取网页",
    "web_search": "搜索网页",
    "js_eval": "运行脚本",
    "read_file": "读取",
    "ls": "列出目录",
    "glob": "查找文件",
    "grep": "搜索",
    "write_todos": "计划",
}
# 工具参数在一行中最多显示的字符数。
_SUMMARY_LIMIT = 160
# 计划中各种状态的标记。
_MARKS = {"completed": "✓", "in_progress": "▸", "pending": "·"}


class Display:
    """终端输出。

    Attributes:
        console: 输出目标。
    """

    def __init__(self, console: Console) -> None:
        """绑定输出目标。

        Args:
            console: 输出目标。
        """
        self.console = console
        # 正在输出文字的子 Agent，主 Agent 为空；没有在输出文字时为 None。
        self._speaker: str | None = None
        # 已经显示过的调用。
        self._shown: set[str] = set()

    def event(self, kind: str, payload: Mapping[str, Any]) -> None:
        """显示一个任务事件，不认识的类型不显示。

        Args:
            kind: 事件类型。
            payload: 事件内容。
        """
        if kind == "text.delta":
            self._speak(payload.get("agent", ""), payload["text"])
            return
        self._pause()
        if kind == "progress" and payload.get("stage") == "started":
            self._started(payload)
        elif kind == "progress" and payload.get("succeeded") is False:
            self.console.print("  [red]没有成功[/red]")
        elif kind == "progress" and payload.get("exit_code"):
            self.console.print(f"  [red]退出码 {payload['exit_code']}[/red]")

    def _speak(self, agent: str, text: str) -> None:
        """显示一段文字，换了 Agent 时另起一行并标明名称。

        Args:
            agent: 子 Agent 的名称；主 Agent 为空。
            text: 文字。
        """
        if agent != self._speaker:
            self._pause()
            self._speaker = agent
            self.console.print(_label(agent), end="")
        self.console.print(text, end="", markup=False, highlight=False)

    def _pause(self) -> None:
        """结束正在输出的文字。"""
        if self._speaker is not None:
            self._speaker = None
            self.console.print()

    def _started(self, payload: Mapping[str, Any]) -> None:
        """显示开始执行的工具。

        Args:
            payload: 事件内容。
        """
        if payload["call"] in self._shown:
            return
        self._shown.add(payload["call"])
        title = _TITLES.get(payload["tool"], payload["tool"])
        self.console.print(
            f"[cyan]●[/cyan] {_label(payload.get('agent', ''))}{escape(title)}", end=""
        )
        arguments = payload.get("arguments", {})
        if text := payload.get("diff") or difference(payload["tool"], arguments):
            self.console.print()
            self.diff(text)
            return
        if payload["tool"] == "write_todos":
            self.console.print()
            for item in arguments.get("todos", []):
                self.console.print(f"  {_MARKS.get(item['status'], '·')} {escape(item['content'])}")
            return
        self.console.print(f" [dim]{escape(summary(arguments))}[/dim]")

    def diff(self, text: str) -> None:
        """显示差异。

        Args:
            text: 统一格式的差异。
        """
        self.console.print(Syntax(text, "diff", background_color="default", word_wrap=True))

    def request(self, request: Mapping[str, Any]) -> None:
        """显示一项待审批的操作。

        Args:
            request: 工具名、参数与说明。
        """
        title = _TITLES.get(request["name"], request["name"])
        self.console.print(f"\n[bold yellow]需要批准：{escape(title)}[/bold yellow]")
        shown = difference(request["name"], request["args"])
        if text := request["description"] if request["name"] == "edit_files" else shown:
            self.diff(text)
            return
        for name, value in request["args"].items():
            self.console.print(f"  {escape(name)}: {escape(_text(value))}")

    def report(self, view: Mapping[str, Any]) -> None:
        """显示任务的结果。

        Args:
            view: 任务内容。
        """
        self.console.print()
        if view["error"]:
            message = view["error"].get("message", view["state"])
            self.console.print(f"[red]任务没有完成：{escape(message)}[/red]")
        if output := view["output"]:
            for item in output["changed"]:
                self.console.print(f"  {item['status']} {escape(item['path'])}")
            verification = output["verification"]
            check = f"：{escape(verification['check'])}" if verification["check"] else ""
            self.console.print(f"{_VERIFICATION[verification['status']]}{check}")
            self._grade(output["grade"])
        usage = view["usage"] or {}
        self.console.print(
            f"[dim]输入 {usage.get('input_tokens', 0)} 令牌，输出 {usage.get('output_tokens', 0)} "
            f"令牌，工具 {usage.get('tool_calls', 0)} 次，任务 {view['run_id']}[/dim]"
        )

    def _grade(self, grade: Mapping[str, Any] | None) -> None:
        """显示评审结论。

        Args:
            grade: 结论；没有评审时为 None。
        """
        if grade and grade["result"] == "satisfied":
            self.console.print("[green]达到完成标准[/green]")
        elif grade:
            reasons = "；".join(grade["gaps"]) or grade["explanation"]
            self.console.print(f"[red]没有达到完成标准：{escape(reasons)}[/red]")

    def note(self, text: str) -> None:
        """显示一行提示。

        Args:
            text: 提示。
        """
        self.console.print(f"[dim]{escape(text)}[/dim]")


def difference(tool: str, arguments: Mapping[str, Any]) -> str:
    """由参数生成 dcode 修改单个文件的差异。

    Args:
        tool: 工具名。
        arguments: 工具参数。

    Returns:
        统一格式的差异；其他工具为空。写入文件时不知道原来的内容，全部显示为新增。
    """
    names = {"write_file": ("", "content"), "edit_file": ("old_string", "new_string")}
    if tool not in names:
        return ""
    before, after = (str(arguments.get(name, "")).splitlines() for name in names[tool])
    path = str(arguments.get("file_path", ""))
    return "\n".join(difflib.unified_diff(before, after, path, path, lineterm=""))


def _label(agent: str) -> str:
    """生成子 Agent 的标注。

    Args:
        agent: 子 Agent 的名称；主 Agent 为空。

    Returns:
        带样式的文字。
    """
    return f"[magenta]{escape(agent)}[/magenta] " if agent else ""


def summary(arguments: Mapping[str, Any]) -> str:
    """用一行文字概括工具参数。

    Args:
        arguments: 工具参数。

    Returns:
        参数值，过长时截断。
    """
    text = " ".join(_text(value) for value in arguments.values()).replace("\n", " ")
    return text if len(text) <= _SUMMARY_LIMIT else f"{text[:_SUMMARY_LIMIT]}…"


def _text(value: Any) -> str:
    """把参数值转换成文字。

    Args:
        value: 参数值。

    Returns:
        文字。
    """
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
