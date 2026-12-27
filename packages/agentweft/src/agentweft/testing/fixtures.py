"""pytest 夹具。在应用的 conftest.py 中写 `pytest_plugins = ["agentweft.testing.fixtures"]` 启用。

- `dsn`：每个测试一个全新的数据库，直接传给 `Stack.running`。
- `postgres`：上述数据库所在的临时 PostgreSQL，整个测试会话共用。
"""

import logging
from collections.abc import Callable, Iterator

import pytest

from agentweft.testing.postgres import LocalPostgres, temporary


def pytest_configure() -> None:
    """测试失败时在日志中显示意外错误的完整说明。"""
    logging.getLogger("agentweft").setLevel(logging.DEBUG)


@pytest.fixture(scope="session")
def postgres() -> Iterator[LocalPostgres]:
    """启动临时数据库，测试会话结束后删除。

    Yields:
        已完成迁移的数据库。
    """
    with temporary() as server:
        yield server


@pytest.fixture
def dsn(postgres: LocalPostgres) -> Callable[[str], str]:
    """提供一个全新的数据库。

    Args:
        postgres: 会话级临时数据库。

    Returns:
        由框架角色得出连接串的函数。
    """
    return postgres.fresh()
