"""HTTP 协议细节：错误响应与链路接入。"""

import contextlib
from typing import Any

from anyio import BrokenResourceError
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from agentweft.kernel.errors import describe
from agentweft.kernel.telemetry import (
    Operation,
    Telemetry,
    continue_trace,
    current_trace_parent,
    trace_id,
)

# 错误码对应的 HTTP 状态码。未列出的按 500 处理。
STATUS = {
    ErrorCode.INVALID_INPUT: 422,
    ErrorCode.UNSUPPORTED: 422,
    ErrorCode.BUDGET_EXHAUSTED: 422,
    ErrorCode.UNAUTHENTICATED: 401,
    ErrorCode.FORBIDDEN: 403,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.CONFLICT: 409,
    ErrorCode.OVERLOADED: 429,
    ErrorCode.DISABLED: 503,
    ErrorCode.UPSTREAM_THROTTLED: 503,
    ErrorCode.UPSTREAM_UNAVAILABLE: 503,
    ErrorCode.UPSTREAM_REJECTED: 502,
    ErrorCode.UPSTREAM_INVALID: 502,
    ErrorCode.UPSTREAM_TIMEOUT: 504,
    ErrorCode.DEADLINE_EXCEEDED: 504,
}


def error_body(error: AgentWeftError) -> dict[str, Any]:
    """生成统一的错误正文。

    Args:
        error: 框架错误。

    Returns:
        包含错误码、说明与链路编号的正文。
    """
    return {"error": {**describe(error), "trace_id": trace_id(current_trace_parent())}}


async def on_agentweft_error(request: Request, error: Exception) -> JSONResponse:
    """返回框架错误。

    Args:
        request: 当前请求。
        error: 框架错误。

    Returns:
        错误响应。
    """
    assert isinstance(error, AgentWeftError)  # noqa: S101 只为该类型注册
    headers = {}
    if error.retry_after_s is not None:
        headers["Retry-After"] = str(max(1, round(error.retry_after_s)))
    return JSONResponse(error_body(error), STATUS.get(error.code, 500), headers)


async def on_invalid_request(request: Request, error: Exception) -> JSONResponse:
    """返回请求格式错误。说明中只包含字段位置，不回显内容。

    Args:
        request: 当前请求。
        error: 请求校验错误。

    Returns:
        错误响应。
    """
    assert isinstance(error, RequestValidationError)  # noqa: S101 只为该类型注册
    places = "; ".join(".".join(map(str, item["loc"])) for item in error.errors())
    problem = AgentWeftError(
        ErrorCode.INVALID_INPUT, f"请求格式不正确: {places}", phase=Phase.ADMISSION
    )
    return await on_agentweft_error(request, problem)


class TraceMiddleware:
    """接上调用方的链路，并在响应头中返回链路编号。

    Attributes:
        app: 下一层应用。
        telemetry: 观测入口。
    """

    def __init__(self, app: ASGIApp, telemetry: Telemetry) -> None:
        """包装应用。

        Args:
            app: 下一层应用。
            telemetry: 观测入口。
        """
        self.app = app
        self.telemetry = telemetry

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """处理一个连接。

        Args:
            scope: 连接信息。
            receive: 接收函数。
            send: 发送函数。
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with (
            continue_trace(Headers(scope=scope)),
            self.telemetry.span(Operation.REQUEST, scope["method"]) as span,
        ):
            number = trace_id(current_trace_parent())

            async def reply(message: Message) -> None:
                """在响应开始时记录状态码并附上链路编号。"""
                if message["type"] == "http.response.start":
                    span.set_attribute("http.response.status_code", message["status"])
                    span.set_attribute("http.route", getattr(scope.get("route"), "path", ""))
                    if number:
                        MutableHeaders(scope=message)["X-Trace-Id"] = number
                await send(message)

            # 客户端在输出途中断开时 FastAPI 的事件流会这样报错。执行已经中止，不算故障。
            with contextlib.suppress(BrokenResourceError):
                await self.app(scope, receive, reply)
