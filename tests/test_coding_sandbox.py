"""编程 Agent 的执行环境：进程清理、文件读写与沙箱的实际拦截效果。

拦截测试需要在没有外层沙箱的终端中执行；系统沙箱不可用时跳过，并说明原因。
自动检查中不允许跳过，否则拦截失效也看不出来。
"""

import asyncio
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NoReturn
from uuid import uuid4

import pytest

from examples.coding.confinement import (
    Boundary,
    bubblewrap,
    host_environment,
    seatbelt,
    system_confinement,
)
from examples.coding.processes import run_process
from examples.coding.sandbox import FileUpdate, WorkspaceSandbox
from tests.coding import unconfined

# 最宽松的沙箱，用来区分“系统不允许启动沙箱”与“本示例的策略有问题”。
_PERMISSIVE = {
    "darwin": ["sandbox-exec", "-p", "(version 1)(allow default)", "/usr/bin/true"],
    "linux": ["bwrap", "--ro-bind", "/", "/", "true"],
}


@pytest.fixture
def boundary(tmp_path: Path) -> Boundary:
    """准备一个工作区，以及不应被看到的内容。

    Args:
        tmp_path: 临时目录。

    Returns:
        沙箱边界，用户目录指向临时目录。
    """
    base = tmp_path.resolve()
    workspace, private = base / "root" / "alice" / "app", base / "state" / "one" / "private"
    home, neighbour = base / "home", base / "root" / "bob" / "app"
    profile = base / "profile"
    memory, plugins, stranger = profile / "alice", profile / "plugins", profile / "bob"
    for directory in (workspace / ".git", private, home / ".ssh", neighbour):
        directory.mkdir(parents=True)
    for directory in (memory, plugins, stranger):
        directory.mkdir(parents=True)
        (directory / "AGENTS.md").write_text("SECRET\n" if directory == stranger else "记忆\n")
    (workspace / "main.py").write_text("LIMIT = 1\n")
    (workspace / ".git" / "config").write_text("[core]\n")
    (workspace / ".env").write_text("SECRET=1\n")
    (home / ".ssh" / "id").write_text("SECRET\n")
    (neighbour / "code.py").write_text("SECRET\n")
    (base / "state" / "one" / "changes.json").write_text("SECRET\n")
    hidden = (base / "root", base / "state", profile)
    return Boundary(workspace, private, memory, plugins, hidden, home)


def _cannot_run(reason: str) -> NoReturn:
    """系统沙箱不可用：本机跳过，自动检查中算失败。

    Args:
        reason: 原因。

    Returns:
        不会返回。
    """
    if os.environ.get("CI"):
        pytest.fail(reason)
    pytest.skip(reason)


def _sandbox(boundary: Boundary) -> WorkspaceSandbox:
    """创建使用系统沙箱的执行环境。只有系统不允许启动沙箱时才跳过，策略本身有问题则失败。

    Args:
        boundary: 沙箱边界。

    Returns:
        执行环境。
    """
    confine = system_confinement()
    if confine is None:
        _cannot_run("本机没有可用的系统沙箱")
    if subprocess.run(_PERMISSIVE[sys.platform], capture_output=True, check=False).returncode:
        _cannot_run("当前终端不能启动任何沙箱，通常因为它本身在沙箱中，请换用系统自带的终端")
    probe = confine(boundary, boundary.workspace, ["/bin/echo", "ok"])
    result = subprocess.run(probe, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"沙箱策略不能使用: {result.stderr}"
    return WorkspaceSandbox(boundary, boundary.workspace, confine)


@pytest.mark.parametrize(
    "command",
    [
        "cat .env",
        "echo x > .env",
        "mv .env visible",
        "echo x >> .git/config",
        "rm -rf .git/config",
        "cat {home}/.ssh/id",
        "echo x > {home}/.ssh/new",
        "echo x > {home}/escaped",
        "cat {root}/bob/app/code.py",
        "ls {root}/bob/app/ | grep code",
        "ln -s {root}/bob/app/code.py link && cat link",
        "cat {state}/one/changes.json",
        "echo x > {state}/one/changes.json",
        "cat {profile}/bob/AGENTS.md",
        "echo x > {profile}/plugins/AGENTS.md",
        "python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\"",
        "python3 -c \"import socket; socket.create_connection(('127.0.0.1', {port}), 3)\"",
    ],
)
def test_confinement_blocks(boundary: Boundary, command: str) -> None:
    """凭据、其他用户的工作区、本应用的状态、.git 与网络都不可用。"""
    sandbox = _sandbox(boundary)

    async def scenario() -> None:
        """在本机监听一个端口，然后执行命令。"""
        server = await asyncio.start_server(lambda *_: None, "127.0.0.1", 0)
        async with server:
            text = command.format(
                home=boundary.home,
                root=boundary.workspace.parents[1],
                state=boundary.private.parents[1],
                profile=boundary.memory.parent,
                port=server.sockets[0].getsockname()[1],
            )
            result = await sandbox.aexecute(text, timeout=20)
        assert "SECRET" not in result.output
        # 被遮盖的文件在 Linux 上表现为空设备，读写都会“成功”；联网则必须失败。
        assert result.exit_code != 0 or "socket" not in command

    asyncio.run(scenario())
    assert (boundary.workspace / ".env").read_text() == "SECRET=1\n"
    assert (boundary.workspace / ".git" / "config").read_text() == "[core]\n"
    assert not (boundary.home / "escaped").exists()
    assert (boundary.plugins / "AGENTS.md").read_text() == "记忆\n"
    assert (boundary.private.parent / "changes.json").read_text() == "SECRET\n"


@pytest.fixture
def others() -> Iterator[list[Path]]:
    """在本机程序共用的临时目录中，放入其他程序的文件。

    Yields:
        文件，结束后删除。
    """
    places = {Path(tempfile.gettempdir()).resolve(), Path("/", "tmp").resolve()}
    # 后一种与 `mktemp` 的随机名称相似，实际是许多系统程序使用的固定名称。
    names = (f"agentweft-{uuid4().hex}", f"com.example.{uuid4().hex[:10]}")
    files = [place / name for place in places for name in names]
    for file in files:
        file.write_text("SECRET\n")
    yield files
    for file in files:
        file.unlink()


def test_shared_temporary_files_are_out_of_reach(boundary: Boundary, others: list[Path]) -> None:
    """其他程序的临时文件不能读取、改写或列出，否则命令可以影响沙箱外的程序；`mktemp` 仍然可用。"""
    sandbox = _sandbox(boundary)

    async def scenario() -> None:
        """逐一尝试，再使用系统自带的 `mktemp`。"""
        await sandbox.prepare()
        for file in others:
            for command in (f"cat {file}", f"echo x > {file}", f"echo x > {file}-new"):
                assert "SECRET" not in (await sandbox.aexecute(command, timeout=20)).output
            listed = await sandbox.aexecute(f"ls {file.parent}", timeout=20)
            assert file.name not in listed.output
        made = 'made=$(mktemp -d) && echo ok > "$made/a" && cat "$made/a" && rm -r "$made"'
        assert (await sandbox.aexecute(made, timeout=20)).output.strip() == "ok"

    asyncio.run(scenario())
    for file in others:
        assert file.read_text() == "SECRET\n"
        assert not file.with_name(f"{file.name}-new").exists()


def test_confinement_allows_normal_development(boundary: Boundary) -> None:
    """工作区可以读写，临时目录与缓存可用，Git 可以读取。"""
    sandbox = _sandbox(boundary)

    async def scenario() -> None:
        """执行常见操作。"""
        await sandbox.prepare()
        for command in (
            "mkdir -p out && echo x > out/a && cat main.py",
            "mktemp && echo x > $TMPDIR/a && mkdir -p $UV_CACHE_DIR",
            "python3 -c 'import tempfile; tempfile.TemporaryFile()'",
            "cat .git/config",
            "git --version",
            f"cat {boundary.memory}/AGENTS.md && echo x > {boundary.memory}/new",
            f"cat {boundary.plugins}/AGENTS.md",
        ):
            result = await sandbox.aexecute(command, timeout=20)
            assert result.exit_code == 0, result.output
            assert "error" not in result.output
        update = FileUpdate(str(boundary.workspace / "main.py"), b"LIMIT = 1\n", b"LIMIT = 2\n")
        assert await sandbox.replace([update]) is None
        # 有一个文件不允许修改时，已经写入的文件要还原。
        denied = FileUpdate(str(boundary.workspace / ".git" / "new"), None, b"x")
        again = FileUpdate(str(boundary.workspace / "main.py"), b"LIMIT = 2\n", b"LIMIT = 3\n")
        assert await sandbox.replace([again, denied]) is not None
        [found, hidden] = await sandbox.adownload_files(
            [str(boundary.workspace / "main.py"), str(boundary.workspace / ".env")]
        )
        assert found.content == b"LIMIT = 2\n"
        assert hidden.content is None

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt 只用于 macOS")
def test_seatbelt_policy_puts_denials_last(boundary: Boundary) -> None:
    """拒绝规则都在放行之后；路径不拼进策略文本；默认不放行网络。"""
    [_, _, policy, *rest] = seatbelt(boundary, boundary.workspace, ["ls"])
    lines = policy.splitlines()
    assert max(i for i, line in enumerate(lines) if line.startswith("(allow")) < min(
        i for i, line in enumerate(lines) if line.startswith("(deny file")
    )
    assert "network-outbound" not in policy
    assert str(boundary.workspace) not in policy
    assert rest[-1] == "ls"


def test_bubblewrap_mounts_masks_last(boundary: Boundary) -> None:
    """后挂载的覆盖先挂载的，因此遮盖必须排在可写目录之后。"""
    arguments = bubblewrap(boundary, boundary.workspace, ["ls"])
    text = " ".join(arguments)
    workspace = boundary.workspace
    order = [
        text.index(part)
        for part in (
            f"--tmpfs {workspace.parents[1]}",
            f"--bind {workspace} {workspace}",
            f"--ro-bind {boundary.plugins} {boundary.plugins}",
            f"--ro-bind {workspace}/.git {workspace}/.git",
            f"--ro-bind /dev/null {workspace}/.env",
            "-- ls",
        )
    ]
    assert order == sorted(order)
    assert "--unshare-all" in arguments


def test_environment_does_not_carry_secrets(
    boundary: Boundary, monkeypatch: pytest.MonkeyPatch
) -> None:
    """模型密钥与数据库口令不会传给命令；网络代理只传给沙箱外的命令。"""
    monkeypatch.setenv("CODING_MODEL_KEY", "SECRET")
    monkeypatch.setenv("AGENTWEFT_DSN", "SECRET")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy")
    inside, outside = boundary.environment(), host_environment()
    assert "SECRET" not in {*inside.values(), *outside.values()}
    assert "HTTPS_PROXY" not in inside
    assert outside["HTTPS_PROXY"] == "http://proxy"
    assert inside["TMPDIR"].startswith(str(boundary.private))


def _run(command: str, **options: float) -> Callable[[Path], tuple[bytes, int | None, bool]]:
    """准备执行一条命令。

    Args:
        command: 命令。
        options: 传给 `run_process` 的选项。

    Returns:
        在指定目录中执行的函数。
    """

    def start(cwd: Path) -> tuple[bytes, int | None, bool]:
        """执行。

        Args:
            cwd: 工作目录。

        Returns:
            输出、退出码与是否截断。
        """
        settings = {"timeout_s": 10.0, "output_limit": 1000, **options}
        done = asyncio.run(
            run_process(
                ["/bin/bash", "-c", command],
                cwd=cwd,
                env=host_environment(),
                timeout_s=settings["timeout_s"],
                output_limit=int(settings["output_limit"]),
            )
        )
        return done.output, done.exit_code, done.truncated

    return start


def test_background_processes_do_not_delay_or_survive(tmp_path: Path) -> None:
    """命令结束后不等待后台进程，并把它们一起结束。"""
    started = time.monotonic()
    output, code, _ = _run("(sleep 2; touch survived) & echo done")(tmp_path)
    assert (output, code) == (b"done\n", 0)
    assert time.monotonic() - started < 1.5
    time.sleep(max(0.0, 2.5 - (time.monotonic() - started)))
    assert not (tmp_path / "survived").exists()


def test_timeout_kills_the_whole_tree(tmp_path: Path) -> None:
    """超时后保留已有输出，并结束全部子进程。"""
    output, code, _ = _run("echo begin; (sleep 1.5; touch survived) ; sleep 9", timeout_s=0.5)(
        tmp_path
    )
    assert (output, code) == (b"begin\n", None)
    time.sleep(1.5)
    assert not (tmp_path / "survived").exists()


def test_output_is_bounded(tmp_path: Path) -> None:
    """输出超过上限时截断，命令仍然正常结束。"""
    output, code, truncated = _run(f"{sys.executable} -c 'print(\"x\" * 5_000_000)'")(tmp_path)
    assert (len(output), code, truncated) == (1000, 0, True)


def test_large_output_can_be_read_back(boundary: Boundary) -> None:
    """输出较多时只返回开头与结尾，完整内容保存在沙箱内的文件中。"""
    sandbox = WorkspaceSandbox(boundary, boundary.workspace, unconfined)

    async def scenario() -> None:
        """产生较多输出，再读取完整内容。"""
        await sandbox.prepare()
        target = str(boundary.private / "output" / "full")
        result = await sandbox.aexecute_with_offload("seq 1 50000", target, max_inline_bytes=1000)
        assert result.offloaded
        assert result.response.exit_code == 0
        assert len(result.response.output) < 5000
        [full] = await sandbox.adownload_files([target])
        assert (full.content or b"").split()[24_999] == b"25000"

    asyncio.run(scenario())


def test_reviewers_can_use_the_sandbox_from_threads(boundary: Boundary) -> None:
    """dcode 的评审在线程中同步读写与执行，结果与异步调用相同。"""
    sandbox = WorkspaceSandbox(boundary, boundary.workspace, unconfined)
    path = str(boundary.workspace / "note.txt")
    assert sandbox.upload_files([(path, b"one")])[0].error is None
    assert sandbox.download_files([path])[0].content == b"one"
    result = sandbox.execute("cat note.txt; exit 3")
    assert (result.output, result.exit_code) == ("one", 3)
