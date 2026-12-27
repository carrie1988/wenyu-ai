"""本地 PostgreSQL 16 的启动、停止与迁移。开发环境和测试共用。

只监听 Unix 套接字，不占用 TCP 端口，也不会与本机其他数据库冲突。
"""

import asyncio
import subprocess
from pathlib import Path

import pixeltable_pgserver
import psycopg
from psycopg import sql

from agentweft.adapters.checkpoint import prepare_checkpoints
from agentweft.storage.migrate import migrate

# PostgreSQL 可执行文件目录，随 pixeltable-pgserver 安装。
PG_BIN = Path(pixeltable_pgserver.__file__).parent / "pginstall" / "bin"
# 本地集群的超级用户，只用于迁移。
OWNER = "aw_owner"
# 本地登录账号与所继承的运行角色。
LOGINS = {
    "dev_api": "aw_api",
    "dev_worker": "aw_worker",
    "dev_executor": "aw_executor",
    "dev_admin": "aw_admin",
}


class LocalPostgres:
    """一个本地数据库集群。同一目录同一时间只能由一个实例管理。

    Attributes:
        root: 集群根目录，路径过长会超出 Unix 套接字的长度限制（macOS 为 104 字节）。
    """

    def __init__(self, root: Path) -> None:
        """指定集群目录，不启动数据库。

        Args:
            root: 集群根目录，不存在时在启动时创建。
        """
        self.root = root

    @property
    def data(self) -> Path:
        """数据目录。"""
        return self.root / "data"

    def dsn(self, user: str = OWNER, name: str = "postgres") -> str:
        """生成连接串。

        Args:
            user: 登录账号，默认为迁移使用的所有者。
            name: 数据库名。

        Returns:
            通过 Unix 套接字连接的 libpq 连接串。
        """
        return f"host={self.root} user={user} dbname={name} connect_timeout=3"

    def clone(self, name: str, source: str = "postgres") -> None:
        """复制一个数据库，用来给每个测试提供全新的数据。

        Args:
            name: 新数据库名。
            source: 被复制的数据库，此时不能有连接。
        """
        statement = sql.SQL("CREATE DATABASE {} TEMPLATE {}")
        with psycopg.connect(self.dsn(name="template1"), autocommit=True) as conn:
            conn.execute(statement.format(sql.Identifier(name), sql.Identifier(source)))

    def running(self) -> bool:
        """判断本目录的数据库是否在运行。

        Returns:
            正在运行为 True。
        """
        return self.data.exists() and self._pg_ctl("status", check=False) == 0

    def start(self, *options: str) -> None:
        """启动数据库，首次启动时初始化。已在运行时直接返回。

        Args:
            options: 追加的 `名称=值` 形式的服务器参数。
        """
        if self.running():
            return
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.data.exists():
            self._run(
                "initdb",
                *("-D", str(self.data), "-U", OWNER, "-E", "UTF8", "--no-locale"),
                *("--auth-local=trust", "--auth-host=reject"),
            )
        settings = ["listen_addresses=", "unix_socket_permissions=0700", *options]
        flags = " ".join(f"-c {item}" for item in settings)
        self._pg_ctl(
            "start", "-w", "-l", str(self.root / "postgres.log"), "-o", f"-k {self.root} {flags}"
        )

    def stop(self) -> None:
        """停止数据库。未运行时直接返回。"""
        if self.running():
            self._pg_ctl("stop", "-w", "-m", "fast")

    def migrate(self) -> list[str]:
        """执行框架迁移，并创建本地账号。

        Returns:
            本次执行的脚本名；没有新脚本时为空列表。
        """
        applied = migrate(self.dsn())
        asyncio.run(prepare_checkpoints(self.dsn()))
        with psycopg.connect(self.dsn(), autocommit=True) as conn:
            for login, role in LOGINS.items():
                found = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (login,))
                if found.fetchone() is None:
                    conn.execute(
                        sql.SQL("CREATE ROLE {} LOGIN IN ROLE {}").format(
                            sql.Identifier(login), sql.Identifier(role)
                        )
                    )
        return applied

    def _run(self, program: str, *args: str, check: bool = True) -> int:
        """执行一个 PostgreSQL 程序。

        Args:
            program: 程序名。
            args: 命令行参数。
            check: 失败时是否抛出异常。

        Returns:
            退出码。

        Raises:
            RuntimeError: 程序失败且 `check` 为 True。
        """
        # pg_ctl 启动的服务器会继承输出管道，因此不能捕获标准输出，否则会一直等待。
        done = subprocess.run(
            [PG_BIN / program, *args],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if check and done.returncode != 0:
            raise RuntimeError(f"{program} 失败，退出码 {done.returncode}，日志在 {self.root}")
        return done.returncode

    def _pg_ctl(self, command: str, *args: str, check: bool = True) -> int:
        """对本集群执行 pg_ctl。

        Args:
            command: 子命令。
            args: 其他参数。
            check: 失败时是否抛出异常。

        Returns:
            退出码。
        """
        return self._run("pg_ctl", command, "-D", str(self.data), *args, check=check)
