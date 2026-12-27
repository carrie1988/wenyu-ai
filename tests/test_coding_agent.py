"""编程 Agent：在完整的框架进程中执行，模型回复预先写好。不检验沙箱的拦截效果。"""

import asyncio
import json
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import JsonValue

from agentweft.contracts import AgentWeftError, ErrorCode, ModelReply, ModelRequest, Phase
from agentweft.testing import call_tool
from tests.coding import (
    Coding,
    CodingStack,
    actions,
    creation,
    edit,
    replacement,
    together,
)
from tests.serving import appeared

# 由角色得出连接串。
type Dsn = Callable[[str], str]


def test_failed_check_is_fixed_and_rerun(tmp_path: Path, dsn: Dsn) -> None:
    """修改、检查失败、修复、同一检查通过，报告如实反映。管道不掩盖失败，生成的缓存不算改动。"""
    check = "mkdir -p __pycache__ && touch __pycache__/main.pyc && grep 'LIMIT = 3' main.py | cat"
    coding = Coding(
        tmp_path,
        call_tool("read_file", file_path=str(tmp_path / "root/alice/app/main.py")),
        edit("main.py", "LIMIT = 1", "LIMIT = 2"),
        call_tool("execute", command=check),
        edit("main.py", "LIMIT = 2", "LIMIT = 3"),
        call_tool("execute", command=check),
        "改好了",
    )

    async def scenario() -> None:
        """执行一轮任务。"""
        async with coding.stack(dsn) as stack:
            output = await stack.finish(await stack.start())
        assert output["reply"] == "改好了"
        assert output["changed"] == [{"path": "main.py", "status": "M"}]
        assert [item["exit_code"] for item in output["commands"]] == [1, 0]
        assert output["verification"] == {"status": "passed", "check": check}
        assert "LIMIT = 1" in coding.results()[0]["content"]

    asyncio.run(scenario())


def test_edit_applies_all_or_nothing(tmp_path: Path, dsn: Dsn) -> None:
    """一次修改多个文件，有一项不成立则全部不改，并把原因告诉模型。"""
    good = replacement("main.py", "LIMIT = 1", "LIMIT = 2")
    missing = replacement("main.py", "不存在的文字", "x")
    created = creation("pkg/new.py", "NEW = 1\n")
    coding = Coding(
        tmp_path,
        call_tool("edit_files", edits=[good, created, missing]),
        call_tool("edit_files", edits=[good, created]),
        "完成",
    )
    seen: list[str] = []
    second = cast(ModelReply, coding.model.steps[1])

    def observe(_: ModelRequest) -> ModelReply:
        """记录第一次修改之后的文件内容。

        Args:
            _: 模型请求。

        Returns:
            第二次修改。
        """
        seen.append((coding.workspace / "main.py").read_text())
        return second

    coding.model.steps[1] = observe

    async def scenario() -> None:
        """执行一轮任务。"""
        async with coding.stack(dsn) as stack:
            output = await stack.finish(await stack.start())
        assert seen == ["LIMIT = 1\n"]
        assert "没有找到 old_text" in coding.results()[0]["content"]
        assert [item["path"] for item in output["changed"]] == ["main.py", "pkg/new.py"]
        assert output["verification"]["status"] == "unverified"

    asyncio.run(scenario())


def test_edit_approval_shows_diff_and_passes_rejection_reason(tmp_path: Path, dsn: Dsn) -> None:
    """审批时能看到差异；拒绝后文件不变，模型得知原因。"""
    coding = Coding(tmp_path, edit("main.py", "LIMIT = 1", "LIMIT = 2"), "好的，不改了")

    async def scenario() -> None:
        """拒绝修改。"""
        async with coding.stack(dsn) as stack:
            run_id = await stack.start(approvals="ask")
            [wait] = await stack.pending(run_id)
            assert "-LIMIT = 1\n+LIMIT = 2" in wait["detail"]["prompt"]
            invalid = await stack.answer(run_id, wait, type="respond", message="x")
            assert invalid.status_code == 422
            await stack.answer(run_id, wait, type="reject", message="上限由运维决定")
            output = await stack.finish(run_id)
        assert "上限由运维决定" in coding.results()[0]["content"]
        assert output["verification"]["status"] == "no_changes"
        assert (coding.workspace / "main.py").read_text() == "LIMIT = 1\n"

    asyncio.run(scenario())


def test_edit_is_refused_when_file_changed_during_approval(tmp_path: Path, dsn: Dsn) -> None:
    """批准的是当时看到的差异；文件在此期间被改过就不再执行。"""
    coding = Coding(tmp_path, edit("main.py", "LIMIT = 1", "LIMIT = 2"), "需要重新读取")

    async def scenario() -> None:
        """等待审批时修改文件，然后批准。"""
        async with coding.stack(dsn) as stack:
            run_id = await stack.start(approvals="ask")
            [wait] = await stack.pending(run_id)
            (coding.workspace / "main.py").write_text("LIMIT = 1\nOTHER = 9\n")
            await stack.approve(run_id, wait)
            output = await stack.finish(run_id)
        assert "等待审批期间被修改过" in coding.results()[0]["content"]
        assert (coding.workspace / "main.py").read_text() == "LIMIT = 1\nOTHER = 9\n"
        # 用户在等待期间所做的修改不算作 Agent 的修改。
        assert output["changed"] == []

    asyncio.run(scenario())


def test_parallel_commands_are_decided_together(tmp_path: Path, dsn: Dsn) -> None:
    """同时提出的命令一起展示、逐项决定，被拒绝的不执行，也不计入报告。"""
    coding = Coding(
        tmp_path,
        together(
            call_tool("execute", command="echo first >> log"),
            call_tool("execute", command="echo second >> log"),
        ),
        "完成",
    )

    async def scenario() -> None:
        """批准一条，拒绝另一条。"""
        async with coding.stack(dsn) as stack:
            run_id = await stack.start(approvals="edits")
            [wait] = await stack.pending(run_id)
            assert [item["args"]["command"] for item in actions(wait)] == [
                "echo first >> log",
                "echo second >> log",
            ]
            incomplete = await stack.answer(run_id, wait, decisions=[{"type": "approve"}])
            assert incomplete.status_code == 422
            choices = [{"type": "approve"}, {"type": "reject", "message": "不需要"}]
            await stack.answer(run_id, wait, decisions=choices)
            output = await stack.finish(run_id)
        assert (coding.workspace / "log").read_text() == "first\n"
        assert [item["command"] for item in output["commands"]] == ["echo first >> log"]
        assert "不需要" in str(coding.results())

    asyncio.run(scenario())


def test_host_commands_and_questions_always_need_the_user(tmp_path: Path, dsn: Dsn) -> None:
    """自动模式下，沙箱外的命令仍然需要审批；提问的回答直接交给模型。"""
    coding = Coding(
        tmp_path,
        call_tool("run_on_host", command="echo host > host.txt; exit 3", reason="演示"),
        call_tool("ask_user", questions=[{"question": "用哪个端口？", "type": "text"}]),
        "知道了",
    )

    async def scenario() -> None:
        """批准命令并回答问题。"""
        async with coding.stack(dsn) as stack:
            run_id = await stack.start(approvals="auto")
            [wait] = await stack.pending(run_id)
            assert not (coding.workspace / "host.txt").exists()
            await stack.approve(run_id, wait)
            [wait] = await stack.pending(run_id, "ask_user")
            await stack.answer(run_id, wait, answers=["8080"])
            output = await stack.finish(run_id)
        assert output["commands"][0]["exit_code"] == 3
        assert output["commands"][0]["sandboxed"] is False
        assert "8080" in coding.results()[-1]["content"]

    asyncio.run(scenario())


def test_interrupted_command_is_not_repeated(tmp_path: Path, dsn: Dsn) -> None:
    """命令执行到一半时进程停止，由另一个进程接管后不重复执行，模型得知结果不明。"""
    coding = Coding(tmp_path, call_tool("execute", command="echo once >> log; sleep 60"), "已检查")
    log = coding.workspace / "log"

    async def scenario() -> None:
        """中途换一套进程。"""
        async with coding.stack(dsn) as stack:
            run_id = await stack.start()
            await appeared(log)
        async with coding.stack(dsn) as stack:
            output = await stack.finish(run_id)
        assert log.read_text() == "once\n"
        assert "不确定是否已经完成" in coding.results()[0]["content"]
        # 中断之前的修改也计入报告。
        assert [item["path"] for item in output["changed"]] == ["log"]

    asyncio.run(scenario())


async def _undo(stack: CodingStack, run_id: str) -> dict[str, object]:
    """撤销一轮任务。

    Args:
        stack: 编程环境。
        run_id: 任务编号。

    Returns:
        撤销任务的最终内容。
    """
    data = {"workspace": "app", "run_id": run_id}
    return await stack.stack.wait(
        "alice", await stack.stack.start("alice", "coding-undo", data), "succeeded", "failed"
    )


def test_undo_restores_files_unless_changed_later(tmp_path: Path, dsn: Dsn) -> None:
    """撤销恢复修改与新建的文件；之后又被修改过时拒绝，且不影响任何文件。"""
    coding = Coding(
        tmp_path,
        call_tool(
            "edit_files",
            edits=[
                replacement("main.py", "LIMIT = 1", "LIMIT = 2"),
                creation("new.py", "NEW = 1\n"),
            ],
        ),
        "完成",
    )
    main, new = coding.workspace / "main.py", coding.workspace / "new.py"

    async def scenario() -> None:
        """先在有冲突时撤销，再恢复原状后撤销。"""
        async with coding.stack(dsn) as stack:
            run_id = await stack.start()
            await stack.finish(run_id)
            new.write_text("NEW = 2\n")
            refused = await _undo(stack, run_id)
            assert "new.py" in str(refused["error"])
            assert (main.read_text(), new.read_text()) == ("LIMIT = 2\n", "NEW = 2\n")
            new.write_text("NEW = 1\n")
            assert (await _undo(stack, run_id))["state"] == "succeeded"
            assert main.read_text() == "LIMIT = 1\n"
            assert not new.exists()
            assert (await _undo(stack, run_id))["state"] == "failed"

    asyncio.run(scenario())


def test_cancelled_run_can_be_steered_and_forked(tmp_path: Path, dsn: Dsn) -> None:
    """打断后带着新的要求继续；从同一个任务继续两次，两个分支互不影响。"""
    coding = Coding(tmp_path, call_tool("execute", command="touch started; sleep 60"))

    async def scenario() -> None:
        """打断，然后继续两次。"""
        async with coding.stack(dsn) as stack:
            first = await stack.start("先跑测试")
            await appeared(coding.workspace / "started")
            async with stack.stack.client("alice") as client:
                (await client.post(f"/v1/runs/{first}/cancel")).raise_for_status()
            await stack.stack.wait("alice", first, "cancelled")
            for text in ("改为只看代码", "改为写文档"):
                coding.model.steps.append("好的")
                await stack.finish(await stack.start(text, continues=first))
                assert coding.asked() == ["先跑测试", text]
            assert (await _undo(stack, first))["state"] == "succeeded"

    asyncio.run(scenario())


def test_other_users_cannot_continue_my_run(tmp_path: Path, dsn: Dsn) -> None:
    """不能接着他人的任务继续，也不能使用他人的工作区。"""
    coding = Coding(tmp_path, "完成")
    (tmp_path / "root" / "bob" / "app").mkdir(parents=True)

    async def scenario() -> None:
        """bob 尝试接着 alice 的任务继续，再尝试进入 alice 的工作区。"""
        async with coding.stack(dsn) as stack:
            mine = await stack.start()
            await stack.finish(mine)
            for task in (
                {"text": "继续", "workspace": "app", "continues": mine},
                {"text": "查看", "workspace": "../alice/app"},
            ):
                run_id = await stack.stack.start("bob", "coding", task)
                run = await stack.stack.wait("bob", run_id, "failed")
                assert run["error"]["code"] in ("not_found", "invalid_input")
        assert len(coding.model.requests) == 1

    asyncio.run(scenario())


def test_fallback_model_is_used_only_before_any_output(tmp_path: Path, dsn: Dsn) -> None:
    """主模型不可用时改用备用模型；请求本身有问题时不改用。"""
    unavailable = AgentWeftError(ErrorCode.UPSTREAM_UNAVAILABLE, "繁忙", phase=Phase.UPSTREAM)
    broken = AgentWeftError(ErrorCode.UPSTREAM_UNAVAILABLE, "中断", phase=Phase.RESULT)
    coding = Coding(tmp_path, unavailable, broken)
    coding.fallback.steps.append("由备用模型回答")

    async def scenario() -> None:
        """先触发切换，再触发不能切换的失败。"""
        async with coding.stack(dsn) as stack:
            assert (await stack.finish(await stack.start()))["reply"] == "由备用模型回答"
            await stack.stack.wait("alice", await stack.start(), "failed")
        assert len(coding.fallback.requests) == 1

    asyncio.run(scenario())


def test_project_instructions_and_skills_reach_the_model(tmp_path: Path, dsn: Dsn) -> None:
    """逐级载入项目说明，同级的 override 优先；列出 Skill 的说明，正文由模型按需读取。"""
    coding = Coding(tmp_path, "完成")
    inner = coding.workspace / "service"
    skill = coding.workspace / ".agents" / "skills" / "release"
    for directory in (inner, skill):
        directory.mkdir(parents=True)
    (coding.workspace / "AGENTS.md").write_text("外层说明")
    (inner / "AGENTS.md").write_text("不应出现")
    (inner / "AGENTS.override.md").write_text("内层说明")
    (skill / "SKILL.md").write_text("---\nname: release\ndescription: 发布流程\n---\n正文在此\n")

    async def scenario() -> None:
        """在子目录中执行。"""
        async with coding.stack(dsn) as stack:
            await stack.finish(await stack.start(directory="service"))
        prompt = str(coding.model.requests[0].messages[0]["content"])
        assert prompt.index("外层说明") < prompt.index("内层说明")
        assert "发布流程" in prompt and f"今天是 {date.today()}" in prompt
        assert "不应出现" not in prompt
        assert "正文在此" not in prompt

    asyncio.run(scenario())


def test_long_history_is_compacted_and_continued(tmp_path: Path, dsn: Dsn) -> None:
    """历史接近上下文长度时自动压缩；下一轮从摘要继续，不再携带全部历史。"""
    coding = Coding(tmp_path, "收到", "这是摘要", "继续完成", context_tokens=28_000)

    async def scenario() -> None:
        """连续三轮。"""
        async with coding.stack(dsn) as stack:
            first = await stack.start("甲" * 48_000)
            await stack.finish(first)
            second = await stack.start("乙" * 48_000, continues=first)
            assert (await stack.finish(second))["reply"] == "继续完成"
            oversized = await stack.start("丙" * 100_000)
            run = await stack.stack.wait("alice", oversized, "failed")
            assert run["error"]["code"] == "invalid_input"
            coding.model.steps.append("好的")
            await stack.finish(await stack.start("第三个要求", continues=second))
        texts = [str(item["content"]) for item in coding.model.requests[-1].messages]
        assert any("这是摘要" in text for text in texts)
        assert not any("甲" * 100 in text for text in texts)

    asyncio.run(scenario())


# 一个只有加法工具的 MCP 服务。
MCP_SERVER = """
from mcp.server.mcpserver import MCPServer
server = MCPServer("math")
@server.tool()
def add(a: int, b: int) -> int:
    return a + b
server.run()
"""


@pytest.mark.parametrize("trusted", [False, True])
def test_mcp_tools_need_approval_unless_trusted(tmp_path: Path, dsn: Dsn, trusted: bool) -> None:
    """MCP 工具默认需要审批；运维列为可信后直接执行。"""
    script = tmp_path / "server.py"
    script.write_text(MCP_SERVER)
    connection = {"command": sys.executable, "args": [str(script)]}
    server = {"connection": connection, "trusted_tools": ["add"] * trusted}
    coding = Coding(tmp_path, call_tool("math_add", a=2, b=3), "是 5", mcp={"math": server})

    async def scenario() -> None:
        """调用一次 MCP 工具。"""
        async with coding.stack(dsn) as stack:
            run_id = await stack.start()
            if not trusted:
                [wait] = await stack.pending(run_id, "math_add")
                await stack.approve(run_id, wait)
            await stack.finish(run_id)
        assert "5" in str(coding.results()[0]["content"])

    asyncio.run(scenario())


def test_delegated_work_is_confined_supervised_and_reported(tmp_path: Path, dsn: Dsn) -> None:
    """子 Agent 的修改与命令同样要审批，计入预算与完成证据；恢复后不重复执行，通知的编号不变。"""
    coding = Coding(
        tmp_path,
        call_tool("task", description="改成 2 并检查", subagent_type="general-purpose"),
        edit("main.py", "LIMIT = 1", "LIMIT = 2"),
        call_tool("execute", command="echo run >> log && test -f main.py"),
        "子 Agent 完成",
        "全部完成",
    )

    async def scenario() -> None:
        """依次批准委派、修改与命令。"""
        async with coding.stack(dsn) as stack:
            run_id = await stack.start(approvals="ask")
            for tool in ("task", "edit_files", "execute"):
                [wait] = await stack.pending(run_id, tool)
                await stack.approve(run_id, wait)
            output = await stack.finish(run_id)
            usage = (await stack.stack.wait("alice", run_id, "succeeded"))["usage"]
            async with stack.stack.client("alice") as client:
                events = (await client.get(f"/v1/runs/{run_id}/events")).text
        lines = [json.loads(line[6:]) for line in events.splitlines() if line.startswith("data:")]
        begun = [item["call"] for item in lines if item.get("stage") == "started"]
        assert len(begun) > len(set(begun)) == 3
        assert output["reply"] == "全部完成"
        assert output["verification"]["status"] == "passed"
        assert (coding.workspace / "log").read_text() == "run\n"
        # 等待审批时不重复计数：一次委派、一次修改、一条命令。
        assert usage["tool_calls"] == 3

    asyncio.run(scenario())


def test_risky_actions_are_reviewed_by_a_classifier(tmp_path: Path, dsn: Dsn) -> None:
    """审查方式下由模型决定放行或拦下，用户不需要参与；沙箱外的命令仍然交给用户。"""

    def judged(decision: str) -> ModelReply:
        """生成审查结果。

        Args:
            decision: allow 或 deny。

        Returns:
            模型回复。
        """
        verdict: dict[str, JsonValue] = {
            "action_index": 0,
            "decision": decision,
            "category": "other_policy",
            "reason": "删除范围过大",
        }
        return call_tool("_ClassifierBatch", decisions=[verdict])

    coding = Coding(
        tmp_path,
        call_tool("execute", command="touch kept"),
        judged("allow"),
        call_tool("execute", command="rm -rf ."),
        judged("deny"),
        call_tool("run_on_host", command="touch host", reason="演示"),
        "完成",
    )

    async def scenario() -> None:
        """只在沙箱外的命令处参与。"""
        async with coding.stack(dsn) as stack:
            run_id = await stack.start(approvals="review")
            [wait] = await stack.pending(run_id, "run_on_host")
            await stack.approve(run_id, wait)
            output = await stack.finish(run_id)
        assert [item["command"] for item in output["commands"]] == ["touch kept", "touch host"]
        assert (coding.workspace / "main.py").exists()
        assert "删除范围过大" in str(coding.results())

    asyncio.run(scenario())


def test_rubric_sends_unfinished_work_back(tmp_path: Path, dsn: Dsn) -> None:
    """给出完成标准时，评审发现没有达到，Agent 得知原因并继续，直到通过。"""

    def graded(passed: bool) -> ModelReply:
        """生成评审结果。

        Args:
            passed: 是否达到标准。

        Returns:
            模型回复。
        """
        criterion: dict[str, JsonValue] = {"name": "上限为 2", "passed": passed}
        if not passed:
            criterion["gap"] = "上限还是 1"
        result = "satisfied" if passed else "needs_revision"
        return call_tool("GraderResponse", result=result, explanation="评审", criteria=[criterion])

    coding = Coding(
        tmp_path,
        "已经完成",
        graded(False),
        edit("main.py", "LIMIT = 1", "LIMIT = 2"),
        "这次改好了",
        graded(True),
    )

    async def scenario() -> None:
        """执行一轮带完成标准的任务。"""
        async with coding.stack(dsn) as stack:
            output = await stack.finish(await stack.start(rubric="上限为 2"))
        assert output["reply"] == "这次改好了"
        assert output["grade"] == {"result": "satisfied", "explanation": "评审", "gaps": []}
        assert (coding.workspace / "main.py").read_text() == "LIMIT = 2\n"

    asyncio.run(scenario())


def test_settings_reach_dcode(tmp_path: Path, dsn: Dsn) -> None:
    """运维可以在实例中调整 dcode 的任何参数，例如关闭子 Agent 之外的提问与解释器。"""
    coding = Coding(tmp_path, "完成", dcode={"enable_ask_user": False, "enable_interpreter": False})

    async def scenario() -> None:
        """执行一轮任务。"""
        async with coding.stack(dsn) as stack:
            await stack.finish(await stack.start())
        tools: Any = coding.model.requests[0].tools
        names = {item["function"]["name"] for item in tools}
        assert not names & {"ask_user", "js_eval"}
        assert names >= {"task", "execute", "write_file", "edit_file", "edit_files", "write_todos"}

    asyncio.run(scenario())
