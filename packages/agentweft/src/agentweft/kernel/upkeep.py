"""后台工作：周期执行，以及各进程共同需要的刷新应用实例与监听数据库通知。"""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from agentweft.kernel.services import Services
from agentweft.kernel.telemetry import log_failure
from agentweft.storage.errors import DatabaseUnavailableError

# 本模块的日志。
_log = logging.getLogger(__name__)


@asynccontextmanager
async def background(work: Awaitable[None]) -> AsyncIterator[None]:
    """在后台执行一项不会自行结束的工作，退出时停止。

    Args:
        work: 要执行的工作。

    Yields:
        工作运行期间。
    """
    job = asyncio.ensure_future(work)
    try:
        yield
    finally:
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)


async def repeat(name: str, work: Callable[[], Awaitable[object]], interval_s: float) -> None:
    """每隔一段时间执行一次，直到被取消。

    一次失败只记录日志，下个周期照常执行。后台任务的错误没有人接收，不在这里处理，
    工作就会悄悄停止，而进程看起来一切正常。

    Args:
        name: 工作名称，用于日志。
        work: 要执行的工作。
        interval_s: 间隔，单位秒。
    """
    while True:
        await asyncio.sleep(interval_s)
        try:
            await work()
        except DatabaseUnavailableError:
            _log.warning("%s失败，稍后重试", name)
        except Exception as error:
            log_failure(name, error)


@asynccontextmanager
async def upkeep(services: Services) -> AsyncIterator[None]:
    """准备业务资源、加载应用实例，并保持后台工作运行。

    有问题的实例只影响自己，其余实例照常服务。发布前应使用 `check` 命令检查全部实例。
    刷新失败时继续使用旧配置。

    Args:
        services: 内核对象，数据库已打开。

    Yields:
        后台工作运行期间。
    """

    async def refresh() -> None:
        """刷新应用实例，并记录有问题的配置。"""
        for problem in await services.directory.refresh():
            _log.error("应用实例配置有问题: %s", problem)

    async with services.resources():
        await refresh()
        async with (
            background(repeat("刷新应用实例", refresh, services.directory.refresh_s)),
            background(services.signals.run()),
        ):
            yield
