"""终端对话：发送要求、显示过程、处理审批、随时打断并调整方向。"""

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from examples.coding.client import RunClient, ServiceError
from examples.coding.command_rules import allowed, rule_for
from examples.coding.display import Display

# 对话中可以使用的命令。
_HELP = """/new 开始新的对话    /undo 撤销上一轮的修改    /approvals ask|edits|auto 调整审批方式
/quit 退出    行尾加反斜杠可以继续输入下一行    执行中按 Ctrl-C 打断，然后输入新的要求"""


@dataclass(slots=True)
class Memory:
    """在本机保存一个工作区最近的任务与免询问规则。

    Attributes:
        file: 保存位置。
        last_run: 最近的任务编号，用来接着上次的对话继续。
        rules: 不再询问的命令前缀。
    """

    file: Path
    last_run: str | None = None
    rules: list[list[str]] = field(default_factory=list)

    @classmethod
    def load(cls, file: Path) -> "Memory":
        """读取保存的内容。

        Args:
            file: 保存位置。

        Returns:
            内容；第一次使用时为空。
        """
        return cls(file, **(json.loads(file.read_text()) if file.exists() else {}))

    def save(self) -> None:
        """保存。"""
        self.file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self.file.with_suffix(".tmp")
        temporary.write_text(json.dumps({"last_run": self.last_run, "rules": self.rules}))
        os.replace(temporary, self.file)


@dataclass(slots=True)
class Approver:
    """请用户处理审批与问题。

    Attributes:
        display: 终端输出。
        memory: 本机保存的免询问规则。
        read: 读取用户的一行输入。
    """

    display: Display
    memory: Memory
    read: Callable[[str], str]

    def decide(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """请用户处理一项审批或问题。

        Args:
            request: 工具名、参数与说明。

        Returns:
            决定，格式由审批中间件规定。
        """
        name, arguments = request["name"], request["args"]
        if name == "ask_user":
            self.display.note(f"\n{arguments['question']}")
            for option in arguments.get("options", []):
                self.display.note(f"  - {option}")
            return {"type": "respond", "message": self.read("回答> ")}
        command = arguments.get("command", "")
        # 只有沙箱内的命令可以不再询问。
        rule = rule_for(command) if name == "execute" else ()
        if rule and allowed(command, self.memory.rules):
            return {"type": "approve"}
        self.display.request(request)
        always = f"  a 批准，并且不再询问 {' '.join(rule)}" if rule else ""
        change = "  e 修改命令" if command else ""
        while True:
            choice = self.read(f"y 批准{always}{change}  n 拒绝> ").strip().lower()
            if choice == "y":
                return {"type": "approve"}
            if choice == "a" and rule:
                self.memory.rules.append(list(rule))
                self.memory.save()
                return {"type": "approve"}
            if choice == "e" and command:
                edited = {**arguments, "command": self.read("命令> ")}
                return {"type": "edit", "edited_action": {"name": name, "args": edited}}
            if choice == "n":
                reason = self.read("原因（会告诉模型，可以留空）> ")
                return {"type": "reject", "message": reason or "用户拒绝了这项操作"}


@dataclass(slots=True)
class Conversation:
    """一个工作区上的连续对话。

    Attributes:
        client: 任务客户端。
        approver: 处理审批与问题。
        workspace: 工作区与工作目录，直接作为任务参数。
        approvals: 审批方式。
    """

    client: RunClient
    approver: Approver
    workspace: Mapping[str, str]
    approvals: str

    @property
    def display(self) -> Display:
        """终端输出。"""
        return self.approver.display

    @property
    def memory(self) -> Memory:
        """本机保存的内容。"""
        return self.approver.memory

    def chat(self) -> None:
        """反复读取要求并执行，直到用户退出。"""
        self.display.note(_HELP)
        while True:
            try:
                text = self._read()
            except (EOFError, KeyboardInterrupt):
                return
            if text == "/quit":
                return
            try:
                self._command(text) if text.startswith("/") else self.turn(text)
            except ServiceError as error:
                self.display.note(f"{error}")

    def turn(self, text: str) -> None:
        """执行一轮任务。被打断时取消任务，之后可以带着新的要求继续。

        Args:
            text: 用户的要求。
        """
        task = {**self.workspace, "text": text, "approvals": self.approvals}
        run_id = self.client.start("coding", {**task, "continues": self.memory.last_run})
        self.memory.last_run = run_id
        self.memory.save()
        try:
            self.follow(run_id)
        except KeyboardInterrupt:
            self.client.cancel(run_id)
            self.display.note("\n已打断。输入新的要求会从这里继续。")

    def follow(self, run_id: str) -> dict[str, Any]:
        """显示任务的过程并处理等待项，直到任务结束。

        Args:
            run_id: 任务编号。

        Returns:
            任务内容。
        """
        decisions: dict[str, Any] = {}
        for kind, payload in self.client.events(run_id):
            self.display.event(kind, payload)
            if kind != "run.waiting":
                continue
            for wait in self.client.view(run_id)["waits"]:
                # 同时有多项时，回答一项后其余的可能重新登记，不再重复询问。
                if wait["wait_id"] not in decisions:
                    decisions[wait["wait_id"]] = self.approver.decide(wait["detail"]["request"])
                self.client.answer(run_id, wait["wait_id"], decisions[wait["wait_id"]])
        view = self.client.view(run_id)
        self.display.report(view)
        return view

    def undo(self, run_id: str) -> dict[str, Any]:
        """撤销一轮任务的修改。

        Args:
            run_id: 任务编号。

        Returns:
            撤销任务的内容。
        """
        data = {"workspace": self.workspace["workspace"], "run_id": run_id}
        undoing = self.client.start("coding-undo", data)
        for _ in self.client.events(undoing):
            pass
        view = self.client.view(undoing)
        if view["error"]:
            self.display.note(f"没有撤销：{view['error']['message']}")
        else:
            paths = [item["path"] for item in view["output"]["restored"]]
            self.display.note(f"已恢复：{', '.join(paths)}")
        return view

    def _read(self) -> str:
        """读取用户的要求，行尾的反斜杠表示还有下一行。

        Returns:
            要求。
        """
        text = self.approver.read("\n> ")
        while text.endswith("\\"):
            text = f"{text[:-1]}\n{self.approver.read('  ')}"
        return text.strip() or "/help"

    def _command(self, text: str) -> None:
        """执行一条对话命令。

        Args:
            text: 命令。
        """
        name, _, argument = text.partition(" ")
        if name == "/new":
            self.memory.last_run = None
            self.memory.save()
            self.display.note("已开始新的对话")
        elif name == "/undo" and self.memory.last_run:
            self.undo(self.memory.last_run)
        elif name == "/approvals" and argument in ("ask", "edits", "auto"):
            self.approvals = argument
            self.display.note(f"审批方式：{argument}")
        else:
            self.display.note(_HELP)
