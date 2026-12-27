"""dcode 自带工具之外的工具：沙箱外的命令、网页读取与搜索，以及 MCP 工具。"""

import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from deepagents_code.mcp_tools import MCPServerInfo, get_mcp_tools
from deepagents_code.tools import create_web_search_tool, fetch_url
from langchain_core.tools import BaseTool, StructuredTool, tool
from pydantic import Field, JsonValue

from examples.coding.confinement import host_environment
from examples.coding.contracts import McpServer
from examples.coding.processes import SHELL, run_process
from examples.coding.sandbox import WorkspaceSandbox
from examples.coding.workspace import replace_file

# 在沙箱外执行命令的工具名。
RUN_ON_HOST = "run_on_host"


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


def web_tools() -> list[BaseTool]:
    """创建 dcode 的联网工具。它们在本进程中执行，不能访问内网地址，默认需要审批。

    Returns:
        读取网页的工具；设置了环境变量 `TAVILY_API_KEY` 时还有搜索工具。
    """
    key = os.environ.get("TAVILY_API_KEY")
    return [tool(fetch_url), *([create_web_search_tool(key)] if key else [])]


@dataclass(frozen=True, slots=True)
class McpTools:
    """已经连接的 MCP 工具。

    Attributes:
        tools: 工具，名称带有服务名前缀。
        servers: 各个服务的状态，dcode 据此告诉模型哪些服务不可用。
    """

    tools: list[BaseTool] = field(default_factory=list)
    servers: list[MCPServerInfo] = field(default_factory=list)


@asynccontextmanager
async def mcp_tools(
    servers: Mapping[str, McpServer], sandbox: WorkspaceSandbox, file: Path
) -> AsyncIterator[McpTools]:
    """用 dcode 连接 MCP 服务，执行期间保持连接。一个服务连接失败不影响其他服务。

    Args:
        servers: 名称与配置。
        sandbox: 执行环境，用来启动不需要联网的服务。
        file: 保存连接参数的位置，不含密钥。

    Yields:
        工具与服务状态。
    """
    if not servers:
        yield McpTools()
        return
    connections = {name: _connection(server, sandbox) for name, server in servers.items()}
    replace_file(file, json.dumps({"mcpServers": connections}))
    tools, manager, found = await get_mcp_tools(str(file))
    try:
        yield McpTools(tools, found)
    finally:
        if manager:
            await manager.cleanup()


def _connection(server: McpServer, sandbox: WorkspaceSandbox) -> dict[str, JsonValue]:
    """生成 dcode 使用的连接参数，本机服务只能看到允许的环境变量。

    Args:
        server: 配置。
        sandbox: 执行环境。

    Returns:
        连接参数。
    """
    given: dict[str, Any] = server.connection
    if "command" not in given:
        return given
    command, environment = [given["command"], *given.get("args", [])], host_environment()
    if server.sandboxed:
        command, environment = sandbox.confined(command), sandbox.boundary.environment()
    return {
        "cwd": str(sandbox.cwd),
        **given,
        "command": command[0],
        "args": command[1:],
        "env": environment | given.get("env", {}),
    }
