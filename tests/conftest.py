"""本仓库测试共用的夹具。"""

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from agentweft.testing.postgres import LocalPostgres, temporary
from tests.kernel import Kernel
from tests.telemetry import Observed

# dcode 在导入时读取这个位置，测试不能使用开发者自己的记忆与配置。
_dcode_home = tempfile.TemporaryDirectory(prefix="aw-dcode-")
# 必须在任何测试导入 dcode 之前设置。
os.environ["DEEPAGENTS_HOME"] = os.path.realpath(_dcode_home.name)

# 框架提供的临时数据库夹具，应用的测试也这样启用。
pytest_plugins = ["agentweft.testing.fixtures"]


@pytest.fixture(scope="session", autouse=True)
def observed() -> Observed:
    """在任何框架对象创建之前配置链路与指标，与真实进程的启动顺序相同。

    Returns:
        已收集的链路与指标。
    """
    return Observed()


@pytest.fixture(scope="module")
def fragile() -> Iterator[LocalPostgres]:
    """提供单独的临时数据库，测试可以随意停止它或修改它的参数。

    Yields:
        已完成迁移的数据库。
    """
    with temporary() as server:
        yield server


@pytest.fixture
def kernel(postgres: LocalPostgres) -> Iterator[Kernel]:
    """提供一个使用全新租户的内核访问对象，测试之间互不影响。

    Args:
        postgres: 会话级临时数据库。

    Yields:
        内核访问对象，测试结束时关闭全部连接。
    """
    instance = Kernel(postgres)
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def short() -> Iterator[Path]:
    """提供路径较短的临时目录，用来存放 Unix 套接字。

    Yields:
        目录，测试结束后删除。
    """
    with tempfile.TemporaryDirectory(prefix="aw-", dir="/tmp") as directory:
        yield Path(directory)
