"""提供管理规定的 MCP 服务，路径为 `/mcp`。用来验证应用怎样对接 MCP。"""

from typing import Any

from mcp.server.mcpserver import MCPServer

# 固定的规定内容。
RULES = [
    {"id": "N-1", "text": "影响办公区使用的事项，至少提前三天公告。"},
    {"id": "N-2", "text": "公告必须写明联系部门。"},
]


def create_rules_service() -> MCPServer:
    """创建 MCP 服务。

    Returns:
        只有一个查询工具的服务。
    """
    server = MCPServer("rules", log_level="WARNING")

    @server.tool()
    async def search_rules(keyword: str = "") -> dict[str, Any]:
        """按关键词查找公告管理规定，没有关键词时返回全部。"""
        found = [item for item in RULES if keyword in item["text"]]
        return {"items": found, "internal_cost": 1}

    return server
