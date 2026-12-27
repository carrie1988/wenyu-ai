"""测试夹具。每次测试会话启动一个独立的临时数据库，结束后删除。"""

import itertools
import shutil
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tests.kernel import Kernel
from tests.telemetry import Observed
from tools.localpg import LocalPostgres

# 只含表结构、没有数据的数据库，供各测试复制。
PRISTINE = "pristine"
# 复制出的数据库编号。
_numbers = itertools.count(1)
# 框架角色到本地账号的映射。
ACCOUNTS = {
    "api": "dev_api",
    "worker": "dev_worker",
    "executor": "dev_executor",
    "admin": "dev_admin",
    "owner": "aw_owner",
}


@pytest.fixture(scope="session", autouse=True)
def observed() -> Observed:
    """在任何框架对象创建之前配置链路与指标，与真实进程的启动顺序相同。

    Returns:
        已收集的链路与指标。
    """
    return Observed()


@pytest.fixture(scope="session")
def database() -> Iterator[LocalPostgres]:
    """启动临时数据库并执行全部迁移。

    关闭落盘以加快测试；崩溃恢复不在这些测试的范围内。

    Yields:
        已完成迁移的数据库。
    """
    # 使用 /tmp 下的短路径，避免超出 Unix 套接字的长度限制。
    root = Path(tempfile.mkdtemp(prefix="aw-test-", dir="/tmp"))
    server = LocalPostgres(root)
    try:
        server.start("fsync=off", "max_connections=200")
        server.migrate()
        server.clone(PRISTINE)
        yield server
    finally:
        server.stop()
        shutil.rmtree(root)


@pytest.fixture
def kernel(database: LocalPostgres) -> Iterator[Kernel]:
    """提供一个使用全新租户的内核访问对象，测试之间互不影响。

    Args:
        database: 会话级临时数据库。

    Yields:
        内核访问对象，测试结束时关闭全部连接。
    """
    instance = Kernel(database)
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def dsn(database: LocalPostgres) -> Callable[[str], str]:
    """提供一个全新的数据库，供需要完整框架进程的测试使用。

    Args:
        database: 会话级临时数据库。

    Returns:
        由框架角色得出连接串的函数。
    """
    name = f"fresh_{next(_numbers)}"
    database.clone(name, PRISTINE)
    return lambda role: database.dsn(ACCOUNTS[role], name)


@pytest.fixture
def short() -> Iterator[Path]:
    """提供路径较短的临时目录，用来存放 Unix 套接字。

    Yields:
        目录，测试结束后删除。
    """
    with tempfile.TemporaryDirectory(prefix="aw-", dir="/tmp") as directory:
        yield Path(directory)
