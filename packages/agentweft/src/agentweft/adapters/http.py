"""访问 HTTP 下游：错误归一、链路透传与通用的只读工具实现。"""

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal

import httpx2
from pydantic import BaseModel

from agentweft.contracts import AgentWeftError, CallContext, ErrorCode, Phase

# 复用的空闲连接恰好被对端关闭时出现的错误。
_DROPPED = (httpx2.RemoteProtocolError, httpx2.ReadError, httpx2.WriteError)

type HeaderSource = Callable[[CallContext], Awaitable[Mapping[str, str]]]


def status_error(status: int, retry_after: str | None = None) -> AgentWeftError:
    """把下游的错误状态码转换成框架错误，保留原状态码。

    Args:
        status: HTTP 状态码，不小于 400。
        retry_after: `Retry-After` 响应头；只识别秒数。

    Returns:
        框架错误。
    """
    if status == 429:
        code, message = ErrorCode.UPSTREAM_THROTTLED, "下游限流"
    elif status == 504:
        code, message = ErrorCode.UPSTREAM_TIMEOUT, "下游超时"
    elif status >= 500:
        code, message = ErrorCode.UPSTREAM_UNAVAILABLE, "下游不可用"
    elif status == 404:
        code, message = ErrorCode.NOT_FOUND, "下游没有找到目标"
    else:
        code, message = ErrorCode.UPSTREAM_REJECTED, "下游拒绝了请求"
    return AgentWeftError(
        code,
        f"{message} ({status})",
        phase=Phase.UPSTREAM,
        retryable=status == 429 or status >= 500,
        upstream_status=status,
        retry_after_s=float(retry_after) if retry_after and retry_after.isdecimal() else None,
    )


def overflow_error() -> AgentWeftError:
    """创建内容过长的错误。

    Returns:
        框架错误。`__cause__` 应为 LangChain 的 `ContextOverflowError`，Agent 据此压缩历史后重试。
    """
    return AgentWeftError(
        ErrorCode.INVALID_INPUT, "内容超出模型的上下文长度", phase=Phase.ADMISSION
    )


def transport_error(error: Exception, *, timed_out: bool) -> AgentWeftError:
    """把连接与超时问题转换成框架错误。

    Args:
        error: 客户端错误。
        timed_out: 是否为超时。

    Returns:
        框架错误，说明中只包含错误类型。
    """
    code = ErrorCode.UPSTREAM_TIMEOUT if timed_out else ErrorCode.UPSTREAM_UNAVAILABLE
    return AgentWeftError(code, type(error).__name__, phase=Phase.UPSTREAM, retryable=True)


async def send(client: httpx2.AsyncClient, request: httpx2.Request, ctx: CallContext) -> Any:
    """发送一次请求并解析 JSON。不重试。

    写动作连接器也可以使用它：除非下游保证某个状态码代表没有生效，否则不要把错误转换成
    `Rejected`，直接抛出即可，框架会按结果不明处理。

    Args:
        client: HTTP 客户端，不得配置自动重试。
        request: 请求。
        ctx: 调用上下文，提供时限与链路标识。

    Returns:
        响应中的 JSON 值。

    Raises:
        AgentWeftError: 连接失败、状态码不小于 400，或响应不是 JSON。
    """
    if ctx.trace_parent:
        request.headers["traceparent"] = ctx.trace_parent
    request.extensions["timeout"] = httpx2.Timeout(ctx.remaining_s()).as_dict()
    try:
        response = await client.send(request)
    except httpx2.HTTPError as error:
        timed_out = isinstance(error, httpx2.TimeoutException)
        raise transport_error(error, timed_out=timed_out) from error
    if response.status_code >= 400:
        raise status_error(response.status_code, response.headers.get("retry-after"))
    try:
        return response.json()
    except ValueError:
        raise AgentWeftError(
            ErrorCode.UPSTREAM_INVALID,
            "下游返回的不是 JSON",
            phase=Phase.RESULT,
            upstream_status=response.status_code,
        ) from None


async def no_headers(ctx: CallContext) -> Mapping[str, str]:
    """不附加请求头。

    Args:
        ctx: 调用上下文，未使用。

    Returns:
        空映射。
    """
    return {}


class HttpTool[In: BaseModel, Out: BaseModel]:
    """把一个 JSON 接口作为只读工具的实现。请求体或查询参数就是工具输入。

    连接中途断开时换一条连接重试一次：下游关闭空闲连接的瞬间复用它，每天都会遇到。

    Attributes:
        client: HTTP 客户端。
        url: 接口地址。
        method: 请求方法。GET 用查询参数传递输入，POST 用 JSON 正文。
        headers: 按上下文生成请求头，用于携带服务凭据与主体。
    """

    def __init__(
        self,
        client: httpx2.AsyncClient,
        url: str,
        *,
        method: Literal["GET", "POST"] = "POST",
        headers: HeaderSource = no_headers,
    ) -> None:
        """绑定接口。

        Args:
            client: HTTP 客户端。
            url: 接口地址。
            method: 请求方法。
            headers: 按上下文生成请求头。
        """
        self.client = client
        self.url = url
        self.method = method
        self.headers = headers

    async def __call__(self, ctx: CallContext, data: In) -> Out:
        """调用接口。

        Args:
            ctx: 调用上下文。
            data: 工具输入。

        Returns:
            响应内容，由内核按输出模型校验。
        """
        content = data.model_dump(mode="json", by_alias=True, exclude_none=True)
        payload: dict[str, Any] = {"params": content} if self.method == "GET" else {"json": content}
        request = self.client.build_request(
            self.method, self.url, headers=dict(await self.headers(ctx)), **payload
        )
        try:
            result: Out = await send(self.client, request, ctx)
        except AgentWeftError as error:
            if not isinstance(error.__cause__, _DROPPED):
                raise
            result = await send(self.client, request, ctx)
        return result
