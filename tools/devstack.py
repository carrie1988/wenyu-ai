"""本地开发环境：PostgreSQL、下游模拟器，以及运行公告示例的框架进程。

用法: python -m tools.devstack {up|down|status|psql|reset|logs}
只管理 `.dev/` 目录下由本工具启动的进程，不影响本机其他服务。
换成自己的应用：设置环境变量 `AGENTWEFT_PLATFORM` 与 `AGENTWEFT_INSTANCES` 后重新执行 up。
"""

import fcntl
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import httpx2

from agentweft.testing.postgres import LOGINS, PG_BIN, LocalPostgres

# 仓库根目录。
ROOT = Path(__file__).resolve().parents[1]
# 运行时文件目录，已加入 .gitignore。
RUNTIME = ROOT / ".dev"
# 平台对象。
PLATFORM = os.environ.get("AGENTWEFT_PLATFORM", "examples.notices.platform:platform")
# 实例文件。
INSTANCES = os.environ.get("AGENTWEFT_INSTANCES", "examples/notices/instances.toml")
# 接口对本机开放的端口。
API_PORT = os.environ.get("AGENTWEFT_API_PORT", "8720")
# 下游模拟器对本机开放的端口。
SIM_PORT = os.environ.get("AGENTWEFT_SIM_PORT", "8710")
# 等待进程就绪的上限，单位秒。
READY_TIMEOUT_S = 20
# 等待进程退出的上限，单位秒。
EXIT_TIMEOUT_S = 40


@dataclass(frozen=True, slots=True)
class Service:
    """一个由本工具启动的进程。

    进程在整个生命周期内持有进程号文件的锁，因此不会把复用了同一进程号的其他程序当成它。

    Attributes:
        runtime: 运行时文件目录。
        name: 名称，用于日志、进程号与套接字文件。
        command: Python 模块与参数。
        env: 附加的环境变量。
        probe: 就绪检查的路径；None 表示没有 HTTP 接口，只确认进程存活。
    """

    runtime: Path
    name: str
    command: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    probe: str | None = None

    def file(self, kind: str) -> Path:
        """得出运行时文件的路径。

        Args:
            kind: `sock`、`pid` 或 `log`。

        Returns:
            文件路径。
        """
        return self.runtime / f"{self.name}.{kind}"

    def running(self) -> bool:
        """判断是否可用。

        Returns:
            有接口的进程能响应，其他进程仍存活时为 True。
        """
        if self.probe is None:
            return self.alive()
        if not self.file("sock").exists():
            return False
        transport = httpx2.HTTPTransport(uds=str(self.file("sock")))
        try:
            with httpx2.Client(transport=transport, timeout=2) as client:
                return client.get(f"http://local{self.probe}").status_code == 200
        except httpx2.HTTPError:
            return False

    def start(self) -> None:
        """启动并等待就绪。已在运行时直接返回。

        Raises:
            RuntimeError: 在限定时间内没有就绪。
        """
        if self.running():
            return
        self.file("sock").unlink(missing_ok=True)
        with self.file("log").open("ab") as log, self.file("pid").open("w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            process = subprocess.Popen(
                [sys.executable, "-m", *self.command],
                cwd=ROOT,
                env={**os.environ, **self.env},
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                pass_fds=(held.fileno(),),
            )
            held.write(str(process.pid))
        deadline = time.monotonic() + READY_TIMEOUT_S
        while not self.running():
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"{self.name} 启动失败，日志在 {self.file('log')}")
            time.sleep(0.1)

    def stop(self) -> None:
        """通知进程退出并等待。没有运行时不做任何事。

        Raises:
            RuntimeError: 在限定时间内没有退出。
        """
        if self.alive():
            self.signal(signal.SIGTERM)
            deadline = time.monotonic() + EXIT_TIMEOUT_S
            while self.alive():
                if time.monotonic() > deadline:
                    raise RuntimeError(f"{self.name} 没有退出，日志在 {self.file('log')}")
                time.sleep(0.05)
        for kind in ("pid", "sock"):
            self.file(kind).unlink(missing_ok=True)

    def signal(self, number: signal.Signals) -> None:
        """向进程发送信号。

        Args:
            number: 信号。
        """
        os.kill(int(self.file("pid").read_text(encoding="utf-8")), number)

    def alive(self) -> bool:
        """判断进程是否存在。

        Returns:
            进程仍持有文件锁时为 True。
        """
        if not self.file("pid").exists():
            return False
        with self.file("pid").open("r+") as held:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False


@dataclass(frozen=True, slots=True, kw_only=True)
class Layout:
    """一套进程使用的数据库、目录与端口。测试用它搭建互不影响的环境。

    Attributes:
        database: 数据库集群。
        name: 数据库名。
        runtime: 运行时文件目录。
        api_port: 接口端口，0 表示由系统分配。
        sim_port: 下游模拟器端口，0 表示由系统分配。
        lease_s: 长任务租约时长，单位秒。
    """

    database: LocalPostgres
    name: str = "postgres"
    runtime: Path = RUNTIME
    api_port: str = API_PORT
    sim_port: str = SIM_PORT
    lease_s: float = 30.0

    def services(self) -> list[Service]:
        """定义全部进程，按启动顺序排列。

        Returns:
            下游模拟器、接口、Worker 与执行器。
        """
        socket = str(self.runtime / "downstream.sock")
        command = ("downstream_sim", "--uds", socket, "--port", self.sim_port)
        api = ("--uds", str(self.runtime / "api.sock"), "--port", self.api_port)
        return [
            Service(self.runtime, "downstream", command, probe="/_sim/records"),
            self._framework("api", *api, probe="/readyz"),
            self._framework("worker", "--lease", str(self.lease_s)),
            self._framework("executor"),
        ]

    def _framework(self, name: str, *options: str, probe: str | None = None) -> Service:
        """定义一个框架进程，各自使用对应角色的数据库账号。

        Args:
            name: 子命令，也是角色名。
            options: 命令行选项。
            probe: 就绪检查的路径。

        Returns:
            进程定义。
        """
        env = {
            "NOTICES_DOWNSTREAM_SOCKET": str(self.runtime / "downstream.sock"),
            "AGENTWEFT_DSN": self.database.dsn(LOGINS[name], self.name),
            # 本地没有真实业务数据，日志显示意外错误的完整说明。
            "AGENTWEFT_LOG_LEVEL": "DEBUG",
        }
        return Service(self.runtime, name, ("agentweft", name, PLATFORM, *options), env, probe)

    def publish(self) -> None:
        """登记发布版本与应用实例。"""
        subprocess.run(
            [sys.executable, "-m", "agentweft", "publish", PLATFORM, INSTANCES],
            cwd=ROOT,
            env={**os.environ, "AGENTWEFT_DSN": self.database.dsn(LOGINS["admin"], self.name)},
            check=True,
        )


def up(database: LocalPostgres) -> None:
    """启动全部组件。

    Args:
        database: 本地数据库。
    """
    database.start()
    print("已执行迁移:", "、".join(database.migrate()) or "无新增")
    layout = Layout(database=database)
    layout.publish()
    for service in layout.services():
        service.start()
    status(database)


def down(database: LocalPostgres) -> None:
    """停止全部组件，保留数据。

    Args:
        database: 本地数据库。
    """
    for service in reversed(Layout(database=database).services()):
        service.stop()
    database.stop()


def status(database: LocalPostgres) -> None:
    """输出各组件状态与连接方式。

    Args:
        database: 本地数据库。
    """
    where = {
        "downstream": f"http://127.0.0.1:{SIM_PORT}/docs",
        "api": f"http://127.0.0.1:{API_PORT}/docs",
    }
    states = [("postgres", database.running(), database.dsn(LOGINS["api"]))]
    for item in Layout(database=database).services():
        states.append((item.name, item.running(), where.get(item.name, "")))
    for name, running, address in states:
        print(f"{name:<12}{'运行中' if running else '未运行'}  {address}")


def main(command: str) -> None:
    """执行一个命令。

    Args:
        command: 子命令。

    Raises:
        SystemExit: 命令不存在。
    """
    database = LocalPostgres(RUNTIME / "pg")
    match command:
        case "up":
            up(database)
        case "down":
            down(database)
            status(database)
        case "status":
            status(database)
        case "psql":
            subprocess.run([PG_BIN / "psql", database.dsn()], check=False)
        case "logs":
            files = sorted(str(path) for path in RUNTIME.glob("*.log"))
            subprocess.run(["/usr/bin/tail", "-n", "40", *files], check=False)
        case "reset":
            # 只删除本工具创建的本地数据库，内容全部可由迁移重建。
            down(database)
            shutil.rmtree(database.root, ignore_errors=True)
            print("本地数据库已清空，执行 up 重新创建")
        case _:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
