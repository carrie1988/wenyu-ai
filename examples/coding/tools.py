"""需要用户参与的工具，以及 MCP 工具。"""

import os
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StdioConnection, StreamableHttpConnection
from langchain_mcp_adapters.tools import load_mcp_tools
from pydantic import Field

from examples.coding.confinement import host_environment
from examples.coding.contracts import McpServer
from examples.coding.processes import SHELL, run_process
from examples.coding.sandbox import WorkspaceSandbox

# 在沙箱外执行命令与向用户提问的工具名。
RUN_ON_HOST, ASK_USER = "run_on_host", "ask_user"


def host_command_tool(cwd: Path, timeout_s: float) -> BaseTool:
    """创建在沙箱外执行命令的工具。每次执行都必须由用户审批。

    Args:
        cwd: 工作目录。
        timeout_s: 时限，单位秒。

    Returns:
        工具，结果附带退出码。
    """

    async def run_on_host(
        command: Annotated[str, Field(description="命令，由 bash 解释")],
        reason: Annotated[str, Field(description="为什么必须在沙箱外执行，展示给用户")],
    ) -> tuple[str, dict[str, int | None]]:
        """在沙箱外执行一条命令，可以联网。用于安装依赖或提交 Git 等沙箱内无法完成的操作。

        Args:
            command: 命令。
            reason: 理由。

        Returns:
            输出与退出码。
        """
        done = await run_process(
            [*SHELL, command], cwd=cwd, env=host_environment(), timeout_s=timeout_s
        )
        state = "超时，已结束" if done.exit_code is None else f"退出码 {done.exit_code}"
        text = f"{done.output.decode(errors='replace')}\n[{state}]"
        return text, {"exit_code": done.exit_code}

    return StructuredTool.from_function(
        coroutine=run_on_host, name=RUN_ON_HOST, response_format="content_and_artifact"
    )


def question_tool() -> BaseTool:
    """创建向用户提问的工具。

    Returns:
        工具。它不会真正执行：审批中间件把用户的回答作为工具结果。
    """

    async def ask_user(
        question: Annotated[str, Field(description="问题")],
        options: Annotated[list[str], Field(description="可供选择的回答，可以为空")],
    ) -> str:
        """向用户提问并等待回答。只在缺少用户才知道的信息时使用。

        Args:
            question: 问题。
            options: 可供选择的回答。

        Returns:
            不会返回。

        Raises:
            RuntimeError: 始终抛出。
        """
        raise RuntimeError("提问必须经过审批中间件")

    return StructuredTool.from_function(coroutine=ask_user, name=ASK_USER)


@asynccontextmanager
async def mcp_tools(
    servers: Mapping[str, McpServer], sandbox: WorkspaceSandbox
) -> AsyncIterator[dict[str, BaseTool]]:
    """连接 MCP 工具服务，执行期间保持连接。

    Args:
        servers: 名称与配置。
        sandbox: 执行环境，用来启动不需要联网的服务。

    Yields:
        工具名与工具，名称带有服务名前缀。
    """
    client = MultiServerMCPClient(
        {name: _connection(server, sandbox) for name, server in servers.items()}
    )
    tools: dict[str, BaseTool] = {}
    async with AsyncExitStack() as opened:
        for name in servers:
            session = await opened.enter_async_context(client.session(name))
            for tool in await load_mcp_tools(session, server_name=name, tool_name_prefix=True):
                tools[tool.name] = tool
        yield tools


def _connection(
    server: McpServer, sandbox: WorkspaceSandbox
) -> StdioConnection | StreamableHttpConnection:
    """生成连接参数。

    Args:
        server: 配置。
        sandbox: 执行环境。

    Returns:
        连接参数。
    """
    if server.url:
        return StreamableHttpConnection(transport="streamable_http", url=server.url)
    command: list[str] = server.command
    environment: dict[str, Any] = host_environment()
    if server.sandboxed:
        command, environment = sandbox.confined(command), sandbox.boundary.environment()
    secrets = {name: os.environ[name] for name in server.env if name in os.environ}
    return StdioConnection(
        transport="stdio",
        command=command[0],
        args=command[1:],
        env=environment | secrets,
        cwd=sandbox.cwd,
    )
