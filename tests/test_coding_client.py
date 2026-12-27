"""编程 Agent 的命令行：连接真实监听的接口，用预先写好的输入代替用户。"""

import asyncio
import io
import json
import signal
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi.sse import KEEPALIVE_COMMENT
from pydantic import JsonValue
from rich.console import Console

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from agentweft.testing import call_tool
from examples.coding.__main__ import main
from examples.coding.client import RunClient, ServiceError
from examples.coding.display import Display
from examples.coding.terminal import Approver, Memory
from tests.coding import Coding, edit
from tests.serving import listening

# 由角色得出连接串。
type Dsn = Callable[[str], str]


def _commandline(coding: Coding, dsn: Dsn, short: Path, *commands: list[str]) -> list[int]:
    """依次执行多条命令行。

    Args:
        coding: 编程环境。
        dsn: 由角色得出连接串。
        short: 存放套接字与客户端状态的目录。
        commands: 每条命令的参数。

    Returns:
        每条命令的退出码。
    """
    common = ["--socket", str(short / "api"), "--state", str(short), "-w", "app"]

    async def scenario() -> list[int]:
        """启动服务并执行。

        Returns:
            退出码。
        """
        async with coding.stack(dsn) as stack, listening(stack.stack, short / "api"):
            return [await asyncio.to_thread(main, [*item, *common]) for item in commands]

    return asyncio.run(scenario())


def _typed(monkeypatch: pytest.MonkeyPatch, *lines: str) -> list[str]:
    """预先写好用户的输入。

    Args:
        monkeypatch: 替换工具。
        lines: 依次输入的内容。

    Returns:
        显示给用户的提示，随输入增加。
    """
    remaining, prompts = iter(lines), []

    def answer(prompt: str = "") -> str:
        """返回下一行输入，用完后表示用户退出。

        Args:
            prompt: 提示。

        Returns:
            输入。

        Raises:
            EOFError: 输入已经用完。
        """
        prompts.append(prompt)
        line = next(remaining, None)
        if line is None:
            raise EOFError
        return line

    monkeypatch.setattr("builtins.input", answer)
    return prompts


def test_exec_reports_result_and_exit_code(
    tmp_path: Path, short: Path, dsn: Dsn, capsys: pytest.CaptureFixture[str]
) -> None:
    """完成时输出摘要与费用，退出码为 0；检查没有通过时为 1。"""
    coding = Coding(
        tmp_path,
        edit("main.py", "LIMIT = 1", "LIMIT = 2"),
        call_tool("execute", command="test -f main.py"),
        "改好了",
        edit("main.py", "LIMIT = 2", "LIMIT = 3"),
        call_tool("execute", command="test -f none"),
        "没有修好",
    )
    command = ["exec", "修改上限", "--prices", "2", "10"]
    assert _commandline(coding, dsn, short, command, ["exec", "再改"]) == [0, 1]
    text = capsys.readouterr().out
    summary, end = json.JSONDecoder().raw_decode(text)
    assert summary["status"] == "completed"
    assert summary["final_answer"] == "改好了"
    assert summary["changed_paths"] == ["main.py"]
    assert summary["verification"]["status"] == "passed"
    assert summary["cost"] == pytest.approx((30 * 2 + 15 * 10) / 1_000_000)
    second = json.loads(text[end:])
    assert second["verification"] == {"status": "failed", "check": "test -f none"}


def test_exec_stops_when_a_human_is_needed(
    tmp_path: Path,
    short: Path,
    dsn: Dsn,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """需要审批时退出码为 2，任务保持等待；之后用 attach 批准并完成。"""
    coding = Coding(
        tmp_path, call_tool("run_on_host", command="touch done", reason="演示"), "已执行"
    )

    async def scenario() -> tuple[int, int]:
        """先无人值守执行，再由用户处理。

        Returns:
            两次的退出码。
        """
        common = ["--socket", str(short / "api"), "--state", str(short), "-w", "app"]
        async with coding.stack(dsn) as stack, listening(stack.stack, short / "api"):
            first = await asyncio.to_thread(main, ["exec", "提交", *common])
            summary = json.loads(capsys.readouterr().out)
            assert summary["approvals"][0]["args"]["command"] == "touch done"
            assert not (coding.workspace / "done").exists()
            _typed(monkeypatch, "y")
            second = await asyncio.to_thread(main, ["attach", summary["run_id"], *common])
        return first, second

    assert asyncio.run(scenario()) == (2, 0)
    assert (coding.workspace / "done").exists()


def test_exec_reports_unavailable_service(short: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """服务没有启动时退出码为 3。"""
    assert main(["exec", "x", "--socket", str(short / "none"), "--state", str(short)]) == 3
    assert "unavailable" in capsys.readouterr().err


def test_chat_approves_remembers_and_undoes(
    tmp_path: Path,
    short: Path,
    dsn: Dsn,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """对话中审批修改、记住命令规则、多轮继续，并撤销最近一轮。"""
    coding = Coding(
        tmp_path,
        edit("main.py", "LIMIT = 1", "LIMIT = 2"),
        call_tool("execute", command="wc -l main.py"),
        call_tool("execute", command="wc main.py"),
        "第一轮完成",
        edit("main.py", "LIMIT = 2", "LIMIT = 3"),
        "第二轮完成",
    )
    prompts = _typed(
        monkeypatch, "改成 2", "y", "a", "/approvals edits", "改成\\", "3", "/undo", "/quit"
    )
    assert _commandline(coding, dsn, short, ["chat"]) == [0]
    # 第二条命令符合刚保存的规则，没有再询问。
    assert sum("批准" in item for item in prompts) == 2
    assert (coding.workspace / "main.py").read_text() == "LIMIT = 2\n"
    assert coding.asked() == ["改成 2", "改成\n3"]
    shown = capsys.readouterr().out
    assert "+LIMIT = 2" in shown
    assert "第一轮完成" in shown
    assert "已恢复：main.py" in shown


def test_chat_rejects_edits_and_answers(
    tmp_path: Path, short: Path, dsn: Dsn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """可以拒绝命令、改写沙箱外的命令，并用编号或文字回答问题，内容都会传给模型。"""
    choices: list[JsonValue] = [{"value": "测试"}, {"value": "文档"}]
    coding = Coding(
        tmp_path,
        call_tool("execute", command="rm -rf /"),
        call_tool("run_on_host", command="echo a > out", reason="演示"),
        call_tool(
            "ask_user",
            questions=[
                {"question": "端口？", "type": "text"},
                {"question": "先做哪个？", "type": "multiple_choice", "choices": choices},
                {"question": "还要做？", "type": "multi_select", "choices": choices},
            ],
        ),
        "完成",
    )
    typed = ("开始", "x", "a", "n", "太危险", "e", "echo b > out", "8080", "2", "1 发布")
    _typed(monkeypatch, *typed)
    assert _commandline(coding, dsn, short, ["chat"]) == [0]
    contents = [str(item["content"]) for item in coding.results()]
    assert "太危险" in contents[0]
    assert all(text in contents[2] for text in ("8080", "文档", '["测试", "发布"]'))
    assert (coding.workspace / "out").read_text() == "b\n"


def test_other_waits_can_be_answered(tmp_path: Path) -> None:
    """信任 Skill 目录时回答是否；不认识的中断原样展示，由用户输入 JSON。"""
    output = io.StringIO()
    typed = iter(["y", "", "不是 JSON", '{"ok": true}'])
    display, memory = Display(Console(file=output)), Memory(tmp_path / "memory")
    approver = Approver(display, memory, lambda _: next(typed))
    trust = {"type": "skill_trust", "skill": "release", "directory": "/skills"}
    assert approver.decide(trust) == {"approved": True}
    assert approver.decide(trust) == {"approved": False}
    assert approver.decide({"type": "mcp_elicitation"}) == {"ok": True}
    assert "mcp_elicitation" in output.getvalue()


def test_interrupt_cancels_and_next_input_continues(
    tmp_path: Path, short: Path, dsn: Dsn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """执行中打断会取消任务；下一条要求从被打断处继续。"""
    coding = Coding(tmp_path, call_tool("execute", command="touch started; sleep 60"), "好的")
    _typed(monkeypatch, "跑测试", "只看代码")
    original = Display.event

    def interrupted(display: Display, kind: str, payload: dict[str, Any]) -> None:
        """第一条命令开始执行时模拟用户按下 Ctrl-C。

        Args:
            display: 终端输出。
            kind: 事件类型。
            payload: 事件内容。

        Raises:
            KeyboardInterrupt: 模拟打断。
        """
        original(display, kind, payload)
        if payload.get("tool") == "execute" and payload["stage"] == "started":
            raise KeyboardInterrupt(signal.SIGINT)

    monkeypatch.setattr(Display, "event", interrupted)
    assert _commandline(coding, dsn, short, ["chat", "--approvals", "auto"]) == [0]
    assert coding.asked() == ["跑测试", "只看代码"]


def test_events_resume_after_connection_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """事件连接中断后从最后收到的序号续读，不丢失也不重复；服务空闲时的心跳被忽略。"""
    monkeypatch.setattr("examples.coding.client._RECONNECT_S", 0.0)
    seen: list[str] = []

    class Broken(httpx2.SyncByteStream):
        """发送一个事件后中断的响应。"""

        def __iter__(self) -> Iterator[bytes]:
            """产生内容。

            Yields:
                一个完整的事件。

            Raises:
                ReadError: 模拟连接中断。
            """
            yield b'id: 1\nevent: progress\ndata: {"n": 1}\n\n'
            yield KEEPALIVE_COMMENT
            raise httpx2.ReadError("中断")

    def respond(request: httpx2.Request) -> httpx2.Response:
        """第一次订阅中断，第二次给出剩余事件。

        Args:
            request: 请求。

        Returns:
            响应。
        """
        if not request.url.path.endswith("/events"):
            return httpx2.Response(200, json={"finished_at": "now"})
        seen.append(request.headers["Last-Event-ID"])
        headers = {"content-type": "text/event-stream"}
        if len(seen) == 1:
            return httpx2.Response(200, headers=headers, stream=Broken())
        body = b'id: 2\nevent: run.succeeded\ndata: {"n": 2}\n\n'
        return httpx2.Response(200, headers=headers, content=body)

    http = httpx2.Client(transport=httpx2.MockTransport(respond), base_url="http://local")
    events = [payload["n"] for _, payload in RunClient(http).events("run")]
    assert events == [1, 2]
    assert seen == ["0", "1"]


def test_service_errors_keep_their_code() -> None:
    """服务返回的错误码原样提供；不是框架格式的响应归为内部错误。"""
    replies = iter(
        [
            httpx2.Response(403, json={"error": {"code": "forbidden", "message": "没有权限"}}),
            httpx2.Response(502, text="<html>"),
        ]
    )
    transport = httpx2.MockTransport(lambda _: next(replies))
    client = RunClient(httpx2.Client(transport=transport, base_url="http://local"))
    for code in ("forbidden", "internal"):
        with pytest.raises(ServiceError) as caught:
            client.view("run")
        assert caught.value.code == code


def test_delegated_work_and_single_file_changes_are_shown() -> None:
    """子 Agent 的文字与操作标明名称；修改单个文件时显示差异；恢复后重复的通知只显示一次。"""
    output = io.StringIO()
    display = Display(Console(file=output, width=200))
    for agent, text in (("", "我来委派"), ("critic", "正在"), ("critic", "审查"), ("", "好的")):
        display.event("text.delta", {"text": text, **({"agent": agent} if agent else {})})
    arguments = {"file_path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}
    started = {"call": "1", "stage": "started", "agent": "critic", "tool": "edit_file"}
    for _ in range(2):
        display.event("progress", {**started, "arguments": arguments})
    display.request({"name": "write_file", "args": {"file_path": "b.py", "content": "y = 1"}})
    lines = [line.rstrip() for line in output.getvalue().splitlines()]
    assert lines[:4] == ["我来委派", "critic 正在审查", "好的", "● critic 修改文件"]
    assert lines.count("+x = 2") == 1
    assert {"-x = 1", "+y = 1"} <= set(lines)


def test_unmet_rubric_fails_the_command(
    tmp_path: Path, short: Path, dsn: Dsn, capsys: pytest.CaptureFixture[str]
) -> None:
    """没有达到完成标准时退出码为 1；再次查看任务时说明差在哪里。"""
    gap: dict[str, JsonValue] = {"name": "有文档", "passed": False, "gap": "缺少 README"}
    graded = call_tool("GraderResponse", result="failed", explanation="无法判断", criteria=[gap])
    coding = Coding(tmp_path, "完成了", graded)
    assert _commandline(coding, dsn, short, ["exec", "写文档", "--rubric", "有文档"]) == [1]
    grade = json.loads(capsys.readouterr().out)["grade"]
    assert grade["gaps"] == ["有文档：缺少 README"]
    output = io.StringIO()
    report = {"changed": [], "verification": {"status": "no_changes", "check": None}}
    view = {"run_id": "1", "error": None, "usage": None, "output": {**report, "grade": grade}}
    Display(Console(file=output, width=200)).report(view)
    assert "没有达到完成标准：有文档：缺少 README" in output.getvalue()


def test_untrusted_text_cannot_change_the_display() -> None:
    """工具参数与错误信息中的标记原样显示，不会被解释成样式。"""
    output = io.StringIO()
    display = Display(Console(file=output, width=200))
    started = {"call": "1", "stage": "started", "tool": "execute"}
    display.event("progress", {**started, "arguments": {"command": "[bold]x[/bold]"}})
    display.event("text.delta", {"text": "[red]y[/red]"})
    assert "[bold]x[/bold]" in output.getvalue()
    assert "[red]y[/red]" in output.getvalue()


def test_model_failure_exits_with_one(tmp_path: Path, short: Path, dsn: Dsn) -> None:
    """模型拒绝请求时任务失败，退出码为 1。"""
    refused = AgentWeftError(ErrorCode.UPSTREAM_REJECTED, "拒绝", phase=Phase.RESULT)
    assert _commandline(Coding(tmp_path, refused), dsn, short, ["exec", "x"]) == [1]
