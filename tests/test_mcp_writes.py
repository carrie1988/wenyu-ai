"""会修改数据的 MCP 工具：作为写动作的连接器，经过审批，结果不明时不会重复写入。"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx2
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer

from agentweft.contracts import CallContext, ConnectorCapability, LookupResult, Recovery
from agentweft.kernel.catalog import BoundConnector
from agentweft.testing import Stack
from examples.notices.contracts import PUBLISH, Notice, Published
from examples.notices.mcp_tool import McpTool
from tests.notices import ADDRESS, Notices, publish

# 由角色得出连接串的函数。
type Dsn = Callable[[str], str]


class PublishArguments(Notice):
    """MCP 写工具的参数：公告内容，加上框架给出的幂等键。

    Attributes:
        idempotency_key: 幂等键。
    """

    idempotency_key: str


class McpPublishConnector:
    """通过 MCP 工具发布公告。

    Attributes:
        capability: 这个 MCP 工具的恢复能力。
        tool: MCP 工具。
    """

    def __init__(self, tool: McpTool[PublishArguments, Any], recovery: Recovery) -> None:
        """绑定 MCP 工具。

        Args:
            tool: MCP 工具。
            recovery: 结果不明时的恢复手段。
        """
        self.capability = ConnectorCapability(recovery, settle_s=0.1, timeout_s=5)
        self.tool = tool

    async def submit(self, ctx: CallContext, idempotency_key: str, data: Notice) -> Published:
        """调用一次。工具报告失败时不能确定没有生效，因此不抛 `Rejected`。

        Args:
            ctx: 调用上下文。
            idempotency_key: 幂等键。
            data: 公告。

        Returns:
            下游回执。
        """
        arguments = PublishArguments(**data.model_dump(), idempotency_key=idempotency_key)
        return Published.model_validate(await self.tool(ctx, arguments))

    async def lookup(
        self, ctx: CallContext, idempotency_key: str, data: Notice
    ) -> LookupResult[Published]:
        """这个 MCP 服务没有提供查询。

        Args:
            ctx: 调用上下文。
            idempotency_key: 幂等键。
            data: 公告。

        Returns:
            不能确定。
        """
        return LookupResult(None, conclusive=False)


class Board:
    """提供发布工具的 MCP 服务，第一次写入之后出现指定的故障。

    Attributes:
        fault: `lost_response` 丢弃响应，`tool_error` 报告失败。
        keyed: 是否认幂等键。
        written: 实际生效的写入。
    """

    def __init__(self, fault: str, *, keyed: bool) -> None:
        """创建服务。

        Args:
            fault: 故障。
            keyed: 是否认幂等键。
        """
        self.fault: str | None = fault
        self.keyed = keyed
        self.written: list[str] = []
        self.server = MCPServer("board", log_level="CRITICAL")
        self.server.tool()(self.publish_notice)

    async def publish_notice(self, title: str, body: str, idempotency_key: str) -> dict[str, str]:
        """发布公告。

        Args:
            title: 标题。
            body: 正文。
            idempotency_key: 幂等键。

        Returns:
            记录编号。

        Raises:
            RuntimeError: 写入之后出错。
        """
        if not self.keyed or idempotency_key not in self.written:
            self.written.append(idempotency_key)
        if self.fault == "tool_error":
            self.fault = None
            raise RuntimeError("写入之后出错")
        return {"record_id": f"M{len(self.written)}"}

    @asynccontextmanager
    async def connected(self) -> AsyncIterator[McpTool[PublishArguments, Any]]:
        """启动服务。

        Yields:
            指向发布工具的调用入口。
        """
        app = self.server.streamable_http_app(stateless_http=True, json_response=True)
        inner = httpx2.ASGITransport(app=app)

        async def forward(request: httpx2.Request) -> httpx2.Response:
            """转发请求，需要时丢弃写入之后的响应。"""
            response = await inner.handle_async_request(request)
            await response.aread()
            if self.fault == "lost_response" and self.written:
                self.fault = None
                raise httpx2.ReadTimeout("响应丢失", request=request)
            return response

        http = httpx2.AsyncClient(transport=httpx2.MockTransport(forward))
        async with self.server.session_manager.run():
            yield McpTool(
                lambda _: Client(streamable_http_client(f"{ADDRESS}/mcp", http_client=http)),
                "publish_notice",
            )


@pytest.fixture(autouse=True)
def quick_reconcile(monkeypatch: pytest.MonkeyPatch) -> None:
    """缩短对账间隔。

    Args:
        monkeypatch: 测试结束后恢复原值。
    """
    monkeypatch.setattr("agentweft.kernel.delivery._MIN_RECONCILE_S", 0.2)


async def _settled(stack: Stack, action_id: str, state: str) -> dict[str, Any]:
    """等待写动作到达指定状态。

    Args:
        stack: 框架进程。
        action_id: 动作编号。
        state: 期望的状态。

    Returns:
        动作及其全部记录。
    """
    async with stack.client("alice") as alice, asyncio.timeout(15):
        while True:
            action: dict[str, Any] = (await alice.get(f"/v1/actions/{action_id}")).json()
            if action["state"] == state:
                return action
            await asyncio.sleep(0.1)


@pytest.mark.parametrize("fault", ["lost_response", "tool_error"])
@pytest.mark.parametrize(
    ("recovery", "final"),
    [(Recovery.IDEMPOTENT_KEY, "succeeded"), (Recovery.MANUAL, "manual")],
)
def test_mcp_write_waits_for_approval_and_takes_effect_once(
    dsn: Dsn, fault: str, recovery: Recovery, final: str
) -> None:
    """批准之前不调用；已写入却没有得到结果时，认幂等键的自动确认，不认的转人工，都只写一次。"""
    board = Board(fault, keyed=recovery is Recovery.IDEMPOTENT_KEY)

    async def scenario() -> None:
        """用 MCP 连接器代替示例的 HTTP 连接器，发布一次。"""
        notices = Notices()
        async with board.connected() as tool:
            connector = BoundConnector(PUBLISH, McpPublishConnector(tool, recovery))
            notices.platform.catalog.connectors[PUBLISH.name, "simulator"] = connector
            async with notices.stack(dsn) as stack:
                _, action_id = await publish(notices, stack)
                await asyncio.sleep(0.3)
                assert board.written == []
                await stack.decide("bob", action_id)
                action = await _settled(stack, action_id, final)
        assert "unknown" in [event["kind"] for event in action["history"]]
        assert len(board.written) == 1

    asyncio.run(scenario())
    assert board.fault is None
