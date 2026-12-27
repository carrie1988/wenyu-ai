"""开发者常见的用错方式：立即失败，并说明错在哪里、应当怎样写。"""

import asyncio
import dataclasses
import itertools
import logging
import subprocess
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from agentweft.__main__ import load_platform
from agentweft.adapters.langgraph import wait_until
from agentweft.contracts import (
    AgentWeftError,
    Application,
    ApprovalMode,
    ApprovalPolicy,
    Budget,
    EventKind,
    Message,
    Mode,
    ModelRole,
    Run,
)
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.errors import ConfigurationError
from agentweft.kernel.publication import InstanceEntry, load_instances
from agentweft.kernel.services import Platform
from agentweft.testing import Bench, ScriptedModel, Users
from tests.notices import Notices, publish
from tests.small import Downstream, Text, application, proposing, running, write_action

type Dsn = Callable[[str], str]

# 模型角色。
WRITER = ModelRole(name="writer", max_output_tokens=10)


# 有必填字段的模型输出。
class Titled(BaseModel):
    # 标题。
    title: str


async def _error(dsn: Dsn, app: Application[Any, Any], text: str, **options: Any) -> str:
    """执行一个会失败的长任务。

    Args:
        dsn: 由角色得出连接串。
        app: 应用。
        text: 输入。
        options: 其他启动参数。

    Returns:
        调用方看到的错误说明。
    """
    async with running(dsn, app, **options) as stack:
        run_id = await stack.start("alice", app.name, {"text": text})
        return str((await stack.wait("alice", run_id, "failed"))["error"]["message"])


async def _bench(handler: Any, *, text: str = "", steps: tuple[Any, ...] = ()) -> Text:
    """在内存中执行一个短请求。

    Args:
        handler: 业务入口。
        text: 输入。
        steps: 模型依次给出的回复。

    Returns:
        输出。
    """
    budget = Budget(wall_s=5, tool_calls=5, model_tokens=1_000)
    catalog, users = Catalog("1"), Users({"alice": {"demo"}})
    catalog.add(application("echo", handler, Mode.INLINE, models=(WRITER,), budget=budget))
    catalog.model("primary", ScriptedModel(*steps))
    config = {"models": {"writer": {"client": "primary", "model": "m"}}}
    entry = InstanceEntry(tenant="local", id="echo", application="echo", config=config)
    platform = Platform(catalog=catalog, identity=users, access=users)
    bench = await Bench.create(platform, [entry])
    outcome = await bench.invoke("echo", {"text": text}, users.principal("alice"))
    assert isinstance(outcome.output, Text)
    return outcome.output


def test_test_stack_reports_the_reason(dsn: Dsn) -> None:
    """测试工具遇到拒绝或失败时说明原因，而不是只给出状态码或无关的错误。"""

    async def expect(reason: str, call: Awaitable[object]) -> None:
        """确认调用失败，并且说明中含有原因。"""
        with pytest.raises(AssertionError, match=reason):
            await call

    async def scenario() -> None:
        """依次触发输入有误、看不到任务、没有在等待输入、没有角色、自批与任务失败。"""
        notices = Notices()
        notices.users.grants["alice"].add("notice.approve")
        notices.users.grants["eve"] = {"notice.use"}
        async with notices.stack(dsn) as stack:
            await expect("text Field required", stack.start("alice", "notice-publishing", {}))
            run_id, action_id = await publish(notices, stack)
            await expect("not_found", stack.wait("bob", run_id))
            await expect("等待 0 项输入", stack.answer("alice", run_id, {}))
            await expect("审批角色", stack.decide("eve", action_id))
            await expect("不能审批自己", stack.decide("alice", action_id))
            await stack.decide("bob", action_id, approve=False)
            notices.model.steps.append("不是 JSON")
            failing = await stack.start("alice", "notice-publishing", {"text": "通知"})
            await expect("failed.*code", stack.wait("alice", failing))

    asyncio.run(scenario())


def test_approval_by_role_needs_a_role() -> None:
    """需要角色批准却没有写角色时，声明的那一刻就失败，而不是上线后永远无法批准。"""
    with pytest.raises(ValueError, match="role"):
        ApprovalPolicy(ApprovalMode.ROLE)


@pytest.mark.parametrize(("key", "problem"), [("", "为空"), (None, "不能包含时间或随机数")])
def test_unusable_business_keys_are_rejected(dsn: Dsn, key: str | None, problem: str) -> None:
    """空键会把不同的写入当成同一次，每次不同的键会造成重复写入：都在登记前拒绝。"""
    numbers = itertools.count()
    declared = write_action("demo.write.v1")
    action = dataclasses.replace(
        declared, business_key=lambda _: str(next(numbers)) if key is None else key
    )
    app = application("demo", proposing(action), actions=(action,))
    connectors = [(action, Downstream())]
    message = asyncio.run(_error(dsn, app, "demo.write.v1 k", connectors=connectors))
    assert problem in message
    assert "demo.write.v1" in message


def test_waiting_outside_a_flow_is_explained(dsn: Dsn) -> None:
    """在流程节点之外等待时，说明应当使用 run_flow。"""

    async def handler(run: Run, data: Text) -> Text:
        """没有启动流程就等待。"""
        wait_until(run, datetime.now(UTC))
        return data

    assert "run_flow" in asyncio.run(_error(dsn, application("demo", handler), "x"))


@pytest.mark.parametrize(
    ("use", "problem"),
    [
        (lambda run: run.publish(EventKind.STARTED, {}), "progress"),
        (lambda run: run.save_session(Text()), "load_session"),
        (lambda run: wait_until(run, datetime.now(UTC)), "长任务"),
    ],
)
def test_misuse_of_the_run_interface_is_explained(use: Any, problem: str) -> None:
    """用错运行接口时，错误说明写明正确做法，不会只显示异常类型。"""

    async def handler(run: Run, data: Text) -> Text:
        """按参数用错一次。"""
        await use(run)
        return data

    with pytest.raises(AgentWeftError, match=problem):
        asyncio.run(_bench(handler))


def test_invalid_model_output_names_the_field() -> None:
    """模型多次输出不合格时，错误列出字段与原因，不包含模型的输出内容。"""

    async def handler(run: Run, data: Text) -> Text:
        """请求结构化输出。"""
        return Text(text=(await run.generate(WRITER, [Message("user", "x")], Titled)).title)

    with pytest.raises(AgentWeftError) as caught:
        asyncio.run(_bench(handler, steps=('{"name": "机密"}',) * 3))
    assert "Titled: title: Field required" in str(caught.value)
    assert "机密" not in str(caught.value)


@pytest.mark.parametrize(("level", "visible"), [("DEBUG", True), ("INFO", False)])
def test_full_reason_is_logged_only_for_debugging(
    caplog: pytest.LogCaptureFixture, level: str, visible: bool
) -> None:
    """意外错误的完整说明只在 DEBUG 级别输出；对外的错误始终只有类型。"""

    async def handler(run: Run, data: Text) -> Text:
        """抛出带有业务内容的错误。"""
        raise KeyError(data.text)

    caplog.set_level(level, logger="agentweft")
    with pytest.raises(AgentWeftError, match="KeyError") as caught:
        asyncio.run(_bench(handler, text="客户名称"))
    assert "客户名称" not in str(caught.value)
    shown = logging.Formatter("%(message)s")
    assert ("客户名称" in "\n".join(map(shown.format, caplog.records))) is visible


@pytest.mark.parametrize(
    ("reference", "problem"),
    [
        ("no_such_module:platform", "No module named 'no_such_module'"),
        ("tests.small:platform", "has no attribute 'platform'"),
        ("tests.small:Text", "不是 Platform 对象"),
    ],
)
def test_wrong_platform_reference_is_explained(reference: str, problem: str) -> None:
    """平台对象写错时说明原因，不显示调用栈。"""
    with pytest.raises(ConfigurationError, match=problem):
        load_platform(reference)


def test_missing_instance_file_is_explained(tmp_path: Path) -> None:
    """实例文件不存在时指出路径。"""
    with pytest.raises(ConfigurationError, match=r"missing\.toml"):
        load_instances(Catalog("1"), tmp_path / "missing.toml")


def test_installed_command_finds_modules_in_the_current_directory(tmp_path: Path) -> None:
    """以 `agentweft` 命令启动时也能导入当前目录中的平台。"""
    (tmp_path / "here.py").write_text("platform = 1\n", "utf-8")
    command = [str(Path(sys.executable).with_name("agentweft")), "check", "here:platform", "x"]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert (done.returncode, "here:platform 是 int" in done.stderr) == (1, True)
