"""各进程共同需要的后台工作：刷新应用实例配置，监听数据库通知。"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from agentweft.kernel.services import Services

# 本模块的日志。
_log = logging.getLogger(__name__)


@asynccontextmanager
async def upkeep(services: Services) -> AsyncIterator[None]:
    """加载应用实例并保持后台工作运行。

    有问题的实例只影响自己，其余实例照常服务。发布前应使用 `check` 命令检查全部实例。

    Args:
        services: 内核对象，数据库已打开。

    Yields:
        后台工作运行期间。
    """
    for problem in await services.directory.refresh():
        _log.error("应用实例配置有问题: %s", problem)
    jobs = [
        asyncio.create_task(services.directory.keep_fresh()),
        asyncio.create_task(services.signals.listen()),
    ]
    try:
        yield
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
