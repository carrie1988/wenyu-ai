"""把任务事件与报告显示在终端上。"""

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
        self._in_text = False

    def event(self, kind: str, payload: Mapping[str, Any]) -> None:
        """显示一个任务事件，不认识的类型不显示。

        Args:
            kind: 事件类型。
            payload: 事件内容。
        """
        if kind == "text.delta":
            self._in_text = True
            self.console.print(payload["text"], end="", markup=False, highlight=False)
            return
        if self._in_text:
            self._in_text = False
            self.console.print()
        if kind == "progress" and payload.get("stage") == "started":
            self._started(payload)
        elif kind == "progress" and payload.get("succeeded") is False:
            self.console.print("  [red]没有成功[/red]")
        elif kind == "progress" and payload.get("exit_code"):
            self.console.print(f"  [red]退出码 {payload['exit_code']}[/red]")

    def _started(self, payload: Mapping[str, Any]) -> None:
        """显示开始执行的工具。

        Args:
            payload: 事件内容。
        """
        title = _TITLES.get(payload["tool"], payload["tool"])
        self.console.print(f"[cyan]●[/cyan] {escape(title)}", end="")
        if "diff" in payload:
            self.console.print()
            self.diff(payload["diff"])
            return
        arguments = payload.get("arguments", {})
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
        if request["name"] == "edit_files":
            self.diff(request["description"])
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
        usage = view["usage"] or {}
        self.console.print(
            f"[dim]输入 {usage.get('input_tokens', 0)} 令牌，输出 {usage.get('output_tokens', 0)} "
            f"令牌，工具 {usage.get('tool_calls', 0)} 次，任务 {view['run_id']}[/dim]"
        )

    def note(self, text: str) -> None:
        """显示一行提示。

        Args:
            text: 提示。
        """
        self.console.print(f"[dim]{escape(text)}[/dim]")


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
