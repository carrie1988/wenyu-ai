"""公告示例的装配：把声明与实现、下游、模型和用户绑定在一起。

真实项目中，用户与权限由公司系统的适配代替，下游地址与凭据来自环境变量。
"""

import os

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from openai import AsyncOpenAI

from agentweft.adapters.http import HttpTool, send
from agentweft.adapters.openai_compatible import OpenAICompatibleModel
from agentweft.contracts import (
    AgentWeftError,
    CallContext,
    ConnectorCapability,
    ErrorCode,
    LookupResult,
    ModelClient,
    Recovery,
    Rejected,
)
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.services import Platform
from agentweft.testing.users import Users
from examples.notices.ask import ASK
from examples.notices.assistant import ASSISTANT
from examples.notices.contracts import PUBLISH, RULES, SEARCH, Notice, Published
from examples.notices.drafting import DRAFTING
from examples.notices.mcp_tool import McpTool
from examples.notices.publishing import PUBLISHING

# 示例用户与权限。
USERS = {
    "alice": {"notice.use", "articles.read", "rules.read", "notice.publish"},
    "bob": {"notice.use", "notice.approve"},
    "ops": {"agentweft.operate"},
}
# 下游明确拒绝、保证没有生效的状态码，由接口约定给出。
_REJECTED = frozenset({400, 409, 422})


class RecordConnector:
    """通过下游的写接口发布公告。

    Attributes:
        capability: 下游恢复能力。
        client: HTTP 客户端，不自动重试。
    """

    def __init__(
        self, client: httpx2.AsyncClient, recovery: Recovery = Recovery.IDEMPOTENT_KEY
    ) -> None:
        """绑定下游。

        Args:
            client: HTTP 客户端。
            recovery: 结果不明时的恢复手段。
        """
        self.capability = ConnectorCapability(recovery=recovery, settle_s=1.0, timeout_s=5.0)
        self.client = client

    async def submit(self, ctx: CallContext, idempotency_key: str, data: Notice) -> Published:
        """发布一次。

        Args:
            ctx: 调用上下文。
            idempotency_key: 幂等键。
            data: 公告。

        Returns:
            下游回执。

        Raises:
            Rejected: 下游明确拒绝。
        """
        request = self.client.build_request(
            "POST",
            "/records",
            json=data.model_dump(),
            headers={"Idempotency-Key": idempotency_key},
        )
        try:
            return Published.model_validate(await send(self.client, request, ctx))
        except AgentWeftError as error:
            if error.upstream_status in _REJECTED:
                raise Rejected("下游拒绝发布", upstream_status=error.upstream_status) from error
            raise

    async def lookup(
        self, ctx: CallContext, idempotency_key: str, data: Notice
    ) -> LookupResult[Published]:
        """按幂等键查询。

        Args:
            ctx: 调用上下文。
            idempotency_key: 幂等键。
            data: 公告，未使用。

        Returns:
            查询结果；下游保证查不到即为没有生效。
        """
        request = self.client.build_request("GET", f"/records/by-key/{idempotency_key}")
        try:
            return LookupResult(
                Published.model_validate(await send(self.client, request, ctx)), conclusive=True
            )
        except AgentWeftError as error:
            if error.code is ErrorCode.NOT_FOUND:
                return LookupResult(None, conclusive=True)
            raise


def _rules_service(http: httpx2.AsyncClient) -> Client:
    """连接提供管理规定的 MCP 服务。

    需要凭据时，由 `http` 携带请求头；需要当前用户的身份时，按 `ctx.principal` 为他换取令牌。

    Args:
        http: HTTP 客户端，由各次连接共用。

    Returns:
        MCP 客户端，进入 `async with` 时才连接。
    """
    return Client(streamable_http_client(str(http.base_url.join("/mcp")), http_client=http))


def build_platform(
    downstream: httpx2.AsyncClient,
    model: ModelClient,
    *,
    users: Users | None = None,
    recovery: Recovery = Recovery.IDEMPOTENT_KEY,
) -> Platform:
    """装配平台。测试用它替换下游与模型。

    Args:
        downstream: 指向下游的 HTTP 客户端。
        model: 模型服务。
        users: 用户与权限；None 表示使用示例用户。
        recovery: 写动作的恢复手段。

    Returns:
        平台装配结果。
    """
    catalog = Catalog("1.0.0")
    for application in (ASK, PUBLISHING, ASSISTANT, DRAFTING):
        catalog.add(application)
    catalog.tool(SEARCH, HttpTool(downstream, "/articles", method="GET"))
    catalog.tool(RULES, McpTool(lambda ctx: _rules_service(downstream), "search_rules"))
    catalog.connector(PUBLISH, RecordConnector(downstream, recovery), environment="simulator")
    catalog.model("primary", model, max_concurrency=20)
    known = users or Users(USERS)
    return Platform(catalog=catalog, identity=known, access=known)


def _platform_from_environment() -> Platform:
    """按环境变量连接下游，供命令行启动使用。

    Returns:
        平台装配结果。
    """
    socket = os.environ.get("NOTICES_DOWNSTREAM_SOCKET")
    address = os.environ.get("NOTICES_DOWNSTREAM_URL", "http://127.0.0.1:8710")

    client = httpx2.AsyncClient(transport=httpx2.AsyncHTTPTransport(uds=socket), base_url=address)
    model = AsyncOpenAI(base_url=f"{address}/v1", api_key="local", http_client=client)
    return build_platform(client, OpenAICompatibleModel(model))


# 命令行使用的平台对象。
platform = _platform_from_environment()
