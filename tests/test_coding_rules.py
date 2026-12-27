"""编程 Agent 中只依赖文本与文件的规则：免询问命令、完成证据、工作区定位与快照。"""

import asyncio
import uuid
from collections.abc import Sequence
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, AnyMessage, ToolCall, ToolMessage

from agentweft.contracts import AgentWeftError
from examples.coding.command_rules import allowed, rule_for
from examples.coding.contracts import Settings
from examples.coding.verification import is_reading, verify
from examples.coding.workspace import Journal, Workspace


@pytest.mark.parametrize(
    ("command", "rule"),
    [
        ("git status --short", ("git", "status")),
        ("uv run pytest -q", ("uv", "run", "pytest")),
        ("python -m unittest", ("python", "-m", "unittest")),
        ("ls -la", ("ls",)),
        ("git", ()),
        ("git -C /tmp status", ()),
        ("uv run python -c 'x'", ()),
        ("python3 -c 'x'", ()),
        ("rm -rf build", ()),
        ("sudo ls", ()),
        ("bash -c ls", ()),
        ("./build.sh", ()),
        ("git status; rm x", ()),
        ("git status && rm x", ()),
        ("echo $(rm x)", ()),
        ("cat a > b", ()),
        ("ls\nrm x", ()),
        ("echo 'unclosed", ()),
    ],
)
def test_only_simple_commands_can_be_remembered(command: str, rule: tuple[str, ...]) -> None:
    """规则精确到子命令；复合命令、删除、提权与内联代码不能保存。"""
    assert rule_for(command) == rule


def test_remembered_rule_matches_the_same_subcommand_only() -> None:
    """保存 git status 之后，git push 仍然需要询问。"""
    rules = [["git", "status"]]
    assert allowed("git status -s", rules)
    assert not allowed("git push", rules)
    assert not allowed("git status; git push", rules)


@pytest.mark.parametrize(
    ("command", "reading"),
    [
        ("cat a.py | grep x | head -3", True),
        ("git log --oneline", True),
        ("git commit -m x", False),
        ("pytest -q", False),
        ("cat a.py && pytest", False),
        ("cat a.py > b.py", False),
        ("echo $HOME", False),
        ("cat a.py | sh", False),
        ("cat 'unclosed", False),
        ("", False),
    ],
)
def test_reading_commands_are_not_checks(command: str, reading: bool) -> None:
    """只读取或搜索内容的命令不算检查；判断不了时当作不是。"""
    assert is_reading(command) is reading


def _turn(*steps: tuple[str, int | None]) -> list[AnyMessage]:
    """生成一轮的消息。

    Args:
        steps: 命令与退出码；命令为 edit 时表示一次文件修改，退出码非 0 表示修改失败。

    Returns:
        消息。
    """
    messages: list[AnyMessage] = []
    for index, (command, code) in enumerate(steps):
        editing = command == "edit"
        name, arguments = ("edit_files", {}) if editing else ("execute", {"command": command})
        call = ToolCall(name=name, args=arguments, id=str(index))
        messages.append(AIMessage(content="", tool_calls=[call]))
        messages.append(
            ToolMessage(
                "",
                tool_call_id=str(index),
                status="error" if code else "success",
                artifact=None if editing or code is None else {"exit_code": code},
            )
        )
    return messages


@pytest.mark.parametrize(
    ("steps", "status"),
    [
        ([("pytest", 0)], "no_changes"),
        ([("pytest", 0), ("edit", 0)], "unverified"),
        ([("edit", 0), ("cat a", 0)], "unverified"),
        ([("edit", 0), ("pytest", None)], "unverified"),
        ([("edit", 0), ("pytest", 0)], "passed"),
        ([("edit", 0), ("pytest", 1), ("ruff check", 0)], "failed"),
        ([("edit", 0), ("pytest", 1), ("pytest", 0)], "passed"),
        ([("edit", 0), ("pytest", 1), ("edit", 0)], "unverified"),
        ([("edit", 0), ("pytest", 0), ("edit", 1)], "passed"),
        ([("edit", 0), ('pytest; echo "exit=$?"', 0)], "unverified"),
        ([("edit", 0), ("pytest || true", 0)], "unverified"),
        ([("edit", 0), ("(pytest); cat log", 0)], "unverified"),
        ([("edit", 0), ("pytest\nprintf done", 0)], "unverified"),
        ([("edit", 0), ("export A=1; pytest", 0)], "passed"),
        ([("edit", 0), ("pytest -k 'a;b' 2>&1 | tail -5", 0)], "passed"),
    ],
)
def test_verification_uses_checks_after_the_last_edit(
    steps: Sequence[tuple[str, int | None]], status: str
) -> None:
    """只有最后一次修改之后、没有掩盖失败的检查才有效；失败的检查必须由同一条命令重新通过。"""
    edited = any(item == ("edit", 0) for item in steps)
    assert verify(_turn(*steps), changed=edited).status == status


def test_changes_made_only_by_commands_are_unverified() -> None:
    """只由命令造成的修改，无法确定检查是否在它之后。"""
    assert verify(_turn(("pytest", 0)), changed=True).status == "unverified"


def _workspace(base: Path, name: str = "app", user: str = "alice") -> Workspace:
    """定位一个工作区。

    Args:
        base: 临时目录。
        name: 工作区名称。
        user: 用户。

    Returns:
        工作区。
    """
    settings = Settings(root=f"{base}/root/{{user}}", state=f"{base}/state")
    return Workspace.locate(settings, user, name)


@pytest.mark.parametrize("name", ["../bob", "/etc", "missing", "link"])
def test_workspace_cannot_leave_the_root(tmp_path: Path, name: str) -> None:
    """不能用相对路径、绝对路径或符号链接离开自己的根目录。"""
    for user in ("alice", "bob"):
        (tmp_path / "root" / user).mkdir(parents=True)
    (tmp_path / "root" / "alice" / "link").symlink_to(tmp_path / "root" / "bob")
    with pytest.raises(AgentWeftError):
        _workspace(tmp_path, name)
    with pytest.raises(AgentWeftError):
        _workspace(tmp_path, "alice", user="..")


def test_root_must_not_contain_the_home_directory() -> None:
    """根目录包含用户目录时拒绝启动，否则沙箱会隐藏其中的开发工具。"""
    with pytest.raises(ValueError, match="用户目录"):
        Workspace.locate(Settings(root="/"), "alice", ".")


def test_undo_skips_changes_made_between_segments(tmp_path: Path) -> None:
    """等待审批期间用户所做的修改不属于任务，撤销时保留。"""
    (tmp_path / "root" / "alice" / "app").mkdir(parents=True)
    workspace = _workspace(tmp_path)
    first, mine, second = (workspace.path / name for name in ("a.txt", "mine.txt", "中文.txt"))
    first.write_text("1\n")

    async def scenario() -> None:
        """两段执行之间由用户修改文件，然后撤销。"""
        journal = Journal(workspace, uuid.uuid4())
        async with journal.recorded():
            first.write_text("2\n")
            (workspace.path / ".env").write_text("SECRET=1\n")
        mine.write_text("用户的修改\n")
        async with journal.recorded():
            second.write_text("新文件\n")
        changed = {item.path: item.status for item in await journal.changes()}
        assert changed == {"a.txt": "M", "中文.txt": "A"}
        await journal.undo()
        assert first.read_text() == "1\n"
        assert mine.read_text() == "用户的修改\n"
        assert not second.exists()

    asyncio.run(scenario())


def test_partial_undo_is_rolled_back(tmp_path: Path) -> None:
    """有两段修改时，较早一段不能撤销，已经撤销的较晚一段也要还原。"""
    (tmp_path / "root" / "alice" / "app").mkdir(parents=True)
    workspace = _workspace(tmp_path)
    first, second = workspace.path / "a.txt", workspace.path / "b.txt"

    async def scenario() -> None:
        """较早一段修改过的文件之后又被用户修改。"""
        journal = Journal(workspace, uuid.uuid4())
        async with journal.recorded():
            first.write_text("agent\n")
        first.write_text("user\n")
        async with journal.recorded():
            second.write_text("agent\n")
        with pytest.raises(AgentWeftError, match=r"a\.txt"):
            await journal.undo()
        assert (first.read_text(), second.read_text()) == ("user\n", "agent\n")

    asyncio.run(scenario())
