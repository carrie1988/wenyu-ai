"""让接口监听真实的套接字，用来测试流式响应、断开连接与停机。"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import uvicorn

from agentweft.testing import Stack


async def appeared(path: Path) -> None:
    """等待文件出现，用来得知命令已经开始执行。

    Args:
        path: 文件。

    Raises:
        AssertionError: 等待过久。
    """
    for _ in range(1000):
        if path.exists():  # noqa: ASYNC240 - 只在测试中使用
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"{path.name} 一直没有出现")


@asynccontextmanager
async def listening(stack: Stack, socket: Path) -> AsyncIterator[uvicorn.Server]:
    """让接口监听 Unix 套接字。

    Args:
        stack: 框架进程。
        socket: 套接字路径，不能过长。

    Yields:
        正在运行的服务。
    """
    app = stack.transport.app
    server = uvicorn.Server(uvicorn.Config(app, uds=str(socket), lifespan="off", log_level="error"))
    serving = asyncio.create_task(server.serve())
    await appeared(socket)
    try:
        yield server
    finally:
        server.should_exit = True
        await serving


def connect(socket: Path, user: str) -> httpx2.AsyncClient:
    """创建访问套接字的客户端。

    Args:
        socket: 套接字路径。
        user: 用户名。

    Returns:
        HTTP 客户端，用完需要关闭。
    """
    return httpx2.AsyncClient(
        transport=httpx2.AsyncHTTPTransport(uds=str(socket)),
        base_url="http://local",
        headers={"Authorization": f"Bearer {user}"},
        timeout=20,
    )
