"""创建 HTTP 应用。"""

import asyncio
import contextlib
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.telemetry import TelemetryConfig

from agentweft.contracts import AgentWeftError
from agentweft.kernel.services import Platform, assemble
from agentweft.kernel.upkeep import upkeep
from agentweft.server import actions, apps, gateway, personal, runs
from agentweft.server.backend import Backend, CurrentBackend
from agentweft.server.protocol import TraceMiddleware, on_agentweft_error, on_invalid_request
from agentweft.storage.actions import ApprovalStore
from agentweft.storage.database import Database
from agentweft.storage.errors import DatabaseUnavailableError

# 链路与指标由框架的中间件产生。FastAPI 自带的默认开启，每个请求会另外多出一条没有步骤的链路。
_NO_TELEMETRY: TelemetryConfig = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
}


def create_app(platform: Platform, dsn: str, *, max_connections: int = 20) -> FastAPI:
    """创建接口进程的应用。启动时连接数据库并加载全部应用实例。

    Args:
        platform: 平台装配。
        dsn: 接口角色的数据库连接串。
        max_connections: 数据库连接数上限。

    Returns:
        可由 uvicorn 运行的应用。
    """
    database = Database(dsn, max_connections=max_connections)
    services = assemble(platform, database)
    backend = Backend(platform, services, ApprovalStore(database), database)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """管理数据库连接与后台刷新。"""
        await database.open()
        try:
            async with upkeep(services):
                yield
        finally:
            await database.close()

    app = FastAPI(
        title="AgentWeft",
        version=platform.catalog.version,
        lifespan=lifespan,
        telemetry=_NO_TELEMETRY,
    )
    app.state.backend = backend
    app.add_middleware(TraceMiddleware, telemetry=services.telemetry)
    app.add_exception_handler(AgentWeftError, on_agentweft_error)
    app.add_exception_handler(RequestValidationError, on_invalid_request)
    for module in (apps, runs, actions, gateway, personal):
        app.include_router(module.router)
    app.add_api_route("/healthz", alive, methods=["GET"], tags=["运行"])
    app.add_api_route("/readyz", ready, methods=["GET"], tags=["运行"])
    # 路径相同时先登记的生效，因此附加的路由放在最后，不能替换框架接口。
    for router in platform.routers:
        app.include_router(router)
    for route in app.routes:
        if isinstance(route, APIRoute):
            # 接口文档只保留面向调用方的说明，去掉函数参数部分。
            route.description = route.description.partition("\n\nArgs:")[0].strip()
    return app


async def alive() -> dict[str, str]:
    """进程存活检查，不访问任何依赖。

    Returns:
        固定内容。
    """
    return {"status": "ok"}


async def ready(backend: CurrentBackend) -> dict[str, str]:
    """就绪检查：配置加载完成即为就绪，同时报告数据库是否可用。

    数据库故障不算未就绪：全部副本共用一个数据库，一起被摘除只会让不依赖它的短请求也中断。

    Args:
        backend: 接口依赖。

    Returns:
        进程状态与数据库状态。
    """
    try:
        async with asyncio.timeout(2):
            await backend.database.call("SELECT 1")
    except TimeoutError, DatabaseUnavailableError:
        return {"status": "ok", "database": "unavailable"}
    return {"status": "ok", "database": "ok"}
