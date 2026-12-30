"""调用 MCP 服务提供的一个工具。

只查询的工具直接登记为 `Tool`；会修改数据的工具由写动作的连接器调用，才有审批和去重。
"""

from collections.abc import Callable

import httpx2
from mcp import Client, MCPError
from pydantic import BaseModel

from agentweft.contracts import AgentWeftError, CallContext, ErrorCode, Phase

# 按调用上下文创建 MCP 客户端。每次调用都新建，因此可以带上当前用户的凭据。
type Connect = Callable[[CallContext], Client]


class McpTool[In: BaseModel, Out: BaseModel]:
    """连接 MCP 服务并调用其中一个工具。登记为 `Tool` 的只能是查询工具。

    登记为 `Tool` 时，权限、时限、次数预算与并发由框架按声明控制，没有声明的返回字段不会交给模型。

    Attributes:
        connect: 创建客户端。
        name: 工具在 MCP 服务中的名称。
    """

    def __init__(self, connect: Connect, name: str) -> None:
        """绑定一个 MCP 工具。

        Args:
            connect: 创建客户端。
            name: 工具在 MCP 服务中的名称。
        """
        self.connect = connect
        self.name = name

    async def __call__(self, ctx: CallContext, data: In) -> Out:
        """调用一次。

        Args:
            ctx: 调用上下文。
            data: 工具输入。

        Returns:
            结构化结果，由框架按输出模型校验。只返回文字的工具，结果在 `result` 字段中。

        Raises:
            AgentWeftError: 服务不可用，或工具报告失败。
        """
        try:
            async with self.connect(ctx) as client:
                reply = await client.call_tool(self.name, data.model_dump(mode="json"))
        # 连接失败与错误状态码由 SDK 放在 `ExceptionGroup` 中抛出。
        except (MCPError, httpx2.HTTPError, ExceptionGroup) as error:
            raise AgentWeftError(
                ErrorCode.UPSTREAM_UNAVAILABLE,
                "MCP 服务不可用",
                phase=Phase.UPSTREAM,
                retryable=True,
            ) from error
        if reply.is_error:
            raise AgentWeftError(
                ErrorCode.UPSTREAM_REJECTED, "MCP 工具报告失败", phase=Phase.UPSTREAM
            )
        result: Out = reply.structured_content
        return result
