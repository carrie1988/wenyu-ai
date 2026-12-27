"""编程 Agent 中只依赖文本与文件的规则：免询问命令、完成证据、工作区定位与快照。"""

import asyncio
import uuid
from collections.abc import Sequence
from pathlib import Path

import pytest

from agentweft.contracts import AgentWeftError
from examples.coding.command_rules import allowed, rule_for
from examples.coding.contracts import Settings
from examples.coding.supervision import Ledger, Record
from examples.coding.verification import is_reading, verify
from examples.coding.workspace import Journal, Workspace, assistant_id, refuse_links_outside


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


def _turn(*steps: tuple[str, int | None]) -> list[Record]:
    """生成一轮的执行记录，每一步在上一步结束之后开始。

    Args:
        steps: 命令与退出码，None 表示中途中断。命令为 edit 时表示一次文件修改，非 0 表示失败。

    Returns:
        执行记录。
    """
    records: list[Record] = []
    for index, (command, code) in enumerate(steps):
        editing = command == "edit"
        record = Record(tool="write_file" if editing else "execute", started=10 * index + 1)
        if not editing:
            record.command = command
        if code is not None:
            record.finished, record.succeeded = record.started + 5, not (editing and code)
            record.exit_code = None if editing else code
        records.append(record)
    return records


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
        ([("edit", 0), ("pytest", 0), ("edit", None)], "unverified"),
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
    assert verify(_turn(*steps), Path("/w"), changed=edited).status == status


def test_changes_made_only_by_commands_are_unverified() -> None:
    """只由命令造成的修改，无法确定检查是否在它之后。"""
    assert verify(_turn(("pytest", 0)), Path("/w"), changed=True).status == "unverified"


def test_checks_overlapping_an_edit_do_not_count() -> None:
    """检查开始时修改还没有完成，例如由子 Agent 同时进行，检查未必看到修改后的内容。"""
    edited = Record(tool="edit_files", started=1, finished=10, succeeded=True)
    check = Record(
        tool="execute", command="pytest", started=5, finished=20, succeeded=True, exit_code=0
    )
    assert verify([edited, check], Path("/w"), changed=True).status == "unverified"


@pytest.mark.parametrize(
    ("path", "status"),
    [("/memory/AGENTS.md", "no_changes"), ("/w/a.py", "unverified"), ("a.py", "unverified")],
)
def test_only_changes_to_the_project_need_checks(path: str, status: str) -> None:
    """更新工作区以外的内容不需要检查，例如用户的长期记忆。"""
    written = Record(tool="write_file", path=path, started=1, finished=2, succeeded=True)
    assert verify([written], Path("/w"), changed=False).status == status


def test_ledger_survives_an_empty_start(tmp_path: Path) -> None:
    """没有登记过任何调用时，记录为空。"""
    assert Ledger(tmp_path / "none").records() == []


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


def test_each_user_has_a_separate_memory(tmp_path: Path) -> None:
    """不同用户的记忆目录不同，彼此不可见，但插件对所有人可读。"""
    (tmp_path / "root/alice/app").mkdir(parents=True)
    (tmp_path / "root/a.lice/app").mkdir(parents=True)
    mine, other = (_workspace(tmp_path, user=user).boundary for user in ("alice", "a.lice"))
    assert mine.memory != other.memory
    assert mine.memory.name == assistant_id("alice")
    assert mine.memory.parent in mine.hidden and other.memory not in mine.writable
    assert mine.plugins == other.plugins


def test_definitions_read_by_the_host_cannot_point_elsewhere(tmp_path: Path) -> None:
    """子 Agent 的定义由本进程直接读取，因此拒绝指向别处的符号链接；内部的链接可以使用。"""
    root, secret = tmp_path.resolve() / "app", tmp_path / "secret.md"
    agents = root / "agents"
    (agents / "critic").mkdir(parents=True)
    secret.write_text("SECRET")
    (agents / "inside").symlink_to(agents / "critic")
    refuse_links_outside(root, "agents", "missing")
    (agents / "critic" / "AGENTS.md").symlink_to(secret)
    with pytest.raises(AgentWeftError):
        refuse_links_outside(root, "agents")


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
