"""用编程 Agent 示例搭建被测环境：临时工作区、预先写好的模型回复，以及完整的框架进程。"""

import asyncio
import dataclasses
import subprocess
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
from pydantic import JsonValue

from agentweft.contracts import ModelReply
from agentweft.kernel.publication import InstanceEntry
from agentweft.testing import ScriptedModel, Stack, call_tool
from examples.coding.confinement import Boundary
from examples.coding.platform import build_platform


def unconfined(boundary: Boundary, cwd: Path, command: Sequence[str]) -> Sequence[str]:
    """不加沙箱，用于不检验拦截效果的测试，使它们在任何环境中都能执行。

    Args:
        boundary: 未使用。
        cwd: 未使用。
        command: 命令。

    Returns:
        原命令。
    """
    return command


def together(*replies: ModelReply) -> ModelReply:
    """合并成一次回复，使模型同时调用多个工具。

    Args:
        replies: 各含一次工具调用的回复。

    Returns:
        合并后的回复。
    """
    calls = tuple(call for reply in replies for call in reply.tool_calls)
    return dataclasses.replace(replies[0], tool_calls=calls)


def edit(path: str, old: str, new: str) -> ModelReply:
    """生成一次替换。

    Args:
        path: 文件。
        old: 原文。
        new: 新文字。

    Returns:
        模型回复。
    """
    return call_tool("edit_files", edits=[replacement(path, old, new)])


def replacement(path: str, old: str, new: str) -> dict[str, JsonValue]:
    """生成 `edit_files` 的一项替换。

    Args:
        path: 文件。
        old: 原文。
        new: 新文字。

    Returns:
        一项修改。
    """
    return {"operation": "replace", "path": path, "old_text": old, "new_text": new}


def creation(path: str, text: str) -> dict[str, JsonValue]:
    """生成 `edit_files` 的一项新建。

    Args:
        path: 文件。
        text: 内容。

    Returns:
        一项修改。
    """
    return {"operation": "create", "path": path, "new_text": text}


def actions(wait: dict[str, Any]) -> list[dict[str, Any]]:
    """列出一个等待项中的操作。

    Args:
        wait: 等待项。

    Returns:
        dcode 的审批含一项或多项操作，本示例的审批只有一项；提问以类型 `ask_user` 作为名称。
    """
    request = wait["detail"]["request"]
    if request.get("type") == "ask_user":
        return [{"name": "ask_user", "args": request}]
    found: list[dict[str, Any]] = request.get("action_requests", [request])
    return found


class Coding:
    """一套独立的编程环境。

    Attributes:
        model: 主模型，测试可以随时追加回复。
        fallback: 备用模型。
        workspace: alice 的工作区。
        platform: 平台装配。
        entries: 应用实例。
    """

    def __init__(self, base: Path, *steps: Any, **settings: Any) -> None:
        """搭建环境，工作区中有一个 Git 仓库与一个文件。

        Args:
            base: 临时目录。
            steps: 模型依次给出的回复。
            settings: 附加的实例参数。
        """
        self.model, self.fallback = ScriptedModel(*steps), ScriptedModel()
        self.workspace = base / "root" / "alice" / "app"
        self.workspace.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(self.workspace)], check=True)  # noqa: S607
        (self.workspace / "main.py").write_text("LIMIT = 1\n")
        self.platform = build_platform(self.model, self.fallback, confine=unconfined)
        shared = {"root": f"{base}/root/{{user}}", "state": f"{base}/state", **settings}
        models = {
            role: {"client": client, "model": "scripted"}
            for role, client in (("coder", "primary"), ("fallback", "fallback"))
        }
        self.entries = [
            InstanceEntry(
                tenant="local",
                id=name,
                application=application,
                config={"settings": shared, **({"models": models} if name == "coding" else {})},
            )
            for name, application in (("coding", "coding.agent"), ("coding-undo", "coding.undo"))
        ]

    @asynccontextmanager
    async def stack(
        self, dsn: Callable[[str], str], *, lease_s: float = 30.0
    ) -> AsyncIterator[CodingStack]:
        """启动完整的框架进程。

        Args:
            dsn: 由角色得出连接串。
            lease_s: 租约时长，单位秒。

        Yields:
            以 alice 的身份操作的环境。
        """
        async with Stack.running(self.platform, self.entries, dsn, lease_s=lease_s) as stack:
            yield CodingStack(stack)

    def results(self) -> list[dict[str, Any]]:
        """列出模型最近一次请求中看到的工具结果。

        Returns:
            工具消息。
        """
        messages: Any = self.model.requests[-1].messages
        return [dict(item) for item in messages if item["role"] == "tool"]

    def asked(self) -> list[str]:
        """列出模型最近一次请求中看到的用户要求，不含 dcode 以用户身份加入的说明。

        Returns:
            用户消息。
        """
        messages: Any = self.model.requests[-1].messages
        texts = [str(item["content"]) for item in messages if item["role"] == "user"]
        return [text for text in texts if not text.startswith("[SYSTEM]")]


class CodingStack:
    """以 alice 的身份使用编程 Agent。

    Attributes:
        stack: 框架进程。
    """

    def __init__(self, stack: Stack) -> None:
        """绑定框架进程。

        Args:
            stack: 框架进程。
        """
        self.stack = stack

    async def start(self, text: str = "修改", approvals: str = "auto", **task: Any) -> str:
        """启动一轮任务。

        Args:
            text: 要求。
            approvals: 审批方式。
            task: 其他任务参数。

        Returns:
            任务编号。
        """
        data = {"text": text, "workspace": "app", "approvals": approvals, **task}
        return await self.stack.start("alice", "coding", data)

    async def finish(self, run_id: str) -> dict[str, Any]:
        """等待任务成功结束。

        Args:
            run_id: 任务编号。

        Returns:
            任务结果。
        """
        output: dict[str, Any] = (await self.stack.wait("alice", run_id, "succeeded"))["output"]
        return output

    async def pending(self, run_id: str, tool: str = "") -> list[dict[str, Any]]:
        """等待任务提出审批或问题。

        Args:
            run_id: 任务编号。
            tool: 期望的工具名；省略时不限。

        Returns:
            全部等待项。

        Raises:
            AssertionError: 一直没有出现期望的工具。
        """
        for _ in range(200):
            waits: list[dict[str, Any]] = (await self.stack.wait("alice", run_id, "waiting"))[
                "waits"
            ]
            if waits and tool in ("", *(item["name"] for item in actions(waits[0]))):
                return waits
            await asyncio.sleep(0.02)
        raise AssertionError(f"没有等到 {tool or '任何等待项'}")

    async def approve(self, run_id: str, wait: dict[str, Any]) -> None:
        """批准一个等待项中的全部操作。

        Args:
            run_id: 任务编号。
            wait: 等待项。
        """
        decision: dict[str, Any] = {"type": "approve"}
        if "action_requests" in wait["detail"]["request"]:
            decision = {"decisions": [decision for _ in actions(wait)]}
        (await self.answer(run_id, wait, **decision)).raise_for_status()

    async def answer(self, run_id: str, wait: dict[str, Any], **decision: Any) -> httpx2.Response:
        """处理一项审批或回答一个问题。

        Args:
            run_id: 任务编号。
            wait: 等待项。
            decision: 回答，格式由提出中断的一方规定。

        Returns:
            接口响应。
        """
        async with self.stack.client("alice") as client:
            return await client.post(
                f"/v1/runs/{run_id}/inputs/{wait['wait_id']}", json={"value": decision}
            )
