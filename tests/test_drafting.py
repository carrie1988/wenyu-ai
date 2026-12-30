"""Skill 与 MCP：团队 Skill 只读，个人 Skill 只对本人有效，MCP 工具受同样的权限与预算控制。"""

import asyncio
import json
import math
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from agentweft.adapters.deepagents import run_agent
from agentweft.contracts import AgentWeftError, CallContext, ErrorCode, Mode, Principal, Run
from agentweft.kernel.errors import MisuseError
from agentweft.testing import Stack, call_tool
from examples.notices import drafting
from examples.notices.contracts import RuleQuery, Rules
from examples.notices.drafting import AGENT, TEAM_SKILLS, DraftRequest
from examples.notices.mcp_tool import McpTool
from tests.notices import ADDRESS, Notices

# 由角色得出连接串的函数。
type Dsn = Callable[[str], str]
# 团队 Skill 在 Agent 中的路径。
SKILL = "/skills/notice-style/SKILL.md"
# 团队 Skill 在仓库中的目录。
SOURCE = Path(drafting.__file__).parent / "skills"
# 直接调用工具实现时的上下文。
CONTEXT = CallContext(
    Principal("local", "alice", "alice"), "notice-drafting", "test", None, None, math.inf
)
# 最终草稿。
FINISH = call_tool("Notice", title="周六停水", body="联系行政部。")


@asynccontextmanager
async def running(notices: Notices, dsn: Dsn) -> AsyncIterator[Stack]:
    """启动框架进程与 MCP 服务。

    Args:
        notices: 示例环境。
        dsn: 由角色得出连接串。

    Yields:
        已就绪的组件。
    """
    simulator = notices.simulator
    async with simulator.router.lifespan_context(simulator), notices.stack(dsn) as stack:
        yield stack


def draft(
    dsn: Dsn, *steps: Any, user: str = "alice", state: str = "succeeded"
) -> tuple[dict[str, Any], list[str]]:
    """起草一次。

    Args:
        dsn: 由角色得出连接串。
        steps: 模型依次给出的回复。
        user: 发起人。
        state: 期望的最终状态。

    Returns:
        已结束的任务，以及模型每次收到的最后一条消息。
    """
    notices = Notices(*steps)

    async def scenario() -> dict[str, Any]:
        """启动并等待结束。"""
        async with running(notices, dsn) as stack:
            run_id = await stack.start(user, "notice-drafting", {"text": "周六停水"})
            return await stack.wait(user, run_id, state)

    run = asyncio.run(scenario())
    requests = notices.model.requests
    assert "公告的结构、用语与检查清单" in str(requests[0].messages[0]["content"])
    assert "不超过 20 个字" not in str(requests[0].messages)
    return run, [str(request.messages[-1]["content"]) for request in requests]


def test_agent_follows_team_skill_and_asks_the_mcp_service(dsn: Dsn) -> None:
    """提示词中只有 Skill 的说明，正文按需读取；MCP 工具只返回声明过的字段，并计入次数。"""
    run, told = draft(
        dsn,
        call_tool("read_file", file_path=SKILL),
        call_tool("rules.search.v1", keyword="联系"),
        FINISH,
    )
    assert "不超过 20 个字" in told[1]
    assert json.loads(told[2]) == {"items": [{"id": "N-2", "text": "公告必须写明联系部门。"}]}
    assert run["output"] == {"title": "周六停水", "body": "联系行政部。"}
    assert run["usage"]["tool_calls"] == 1


def test_agent_cannot_change_team_skills(dsn: Dsn) -> None:
    """改写、新增和读取目录之外的文件都被拒绝，磁盘上的内容不变。"""
    before = {path: path.read_bytes() for path in SOURCE.rglob("*") if path.is_file()}
    _, told = draft(
        dsn,
        call_tool("edit_file", file_path=SKILL, old_string="20", new_string="99"),
        call_tool("write_file", file_path="/skills/other/SKILL.md", content="x"),
        call_tool("read_file", file_path="/skills/../contracts.py"),
        FINISH,
    )
    assert all("permission denied" in text for text in told[1:3])
    assert "RULES" not in told[3]
    assert {path: path.read_bytes() for path in SOURCE.rglob("*") if path.is_file()} == before


def test_mcp_tool_needs_permission(dsn: Dsn) -> None:
    """没有工具权限时任务失败，不会访问 MCP 服务。"""
    run, _ = draft(dsn, call_tool("rules.search.v1"), FINISH, user="bob", state="failed")
    assert run["error"]["code"] == "forbidden"


def test_personal_skill_applies_only_to_its_owner(dsn: Dsn) -> None:
    """个人 Skill 保存并启用后，正文进入用户消息；其他人用同样的名称得到“不存在”。"""
    notices = Notices(FINISH)
    path = "/v1/apps/notice-drafting/skills/my-style"

    async def scenario() -> None:
        """由 alice 保存，再由两个人分别使用。"""
        async with running(notices, dsn) as stack:
            async with stack.client("alice") as alice:
                saved = await alice.put(path, json={"document": "多用短句", "generation": 0})
                chosen = {"revision": saved.json()["revision"], "generation": 1}
                (await alice.post(f"{path}/activation", json=chosen)).raise_for_status()
            request = {"text": "周六停水", "style": "my-style"}
            await stack.wait("alice", await stack.start("alice", "notice-drafting", request))
            failed = await stack.start("bob", "notice-drafting", request)
            assert (await stack.wait("bob", failed, "failed"))["error"]["code"] == "not_found"

    asyncio.run(scenario())
    [request] = notices.model.requests
    system, *_, user = (str(message["content"]) for message in request.messages)
    assert "多用短句" in user and "多用短句" not in system


def _refuse(request: httpx2.Request) -> httpx2.Response:
    """模拟连接不上的服务。

    Args:
        request: 请求。

    Returns:
        不会返回。

    Raises:
        ConnectError: 始终抛出。
    """
    raise httpx2.ConnectError("拒绝连接", request=request)


@pytest.mark.parametrize(
    ("respond", "tool", "code"),
    [
        (_refuse, "search_rules", ErrorCode.UPSTREAM_UNAVAILABLE),
        (lambda _: httpx2.Response(503), "search_rules", ErrorCode.UPSTREAM_UNAVAILABLE),
        (None, "missing", ErrorCode.UPSTREAM_REJECTED),
    ],
)
def test_mcp_failures_keep_their_meaning(respond: Any, tool: str, code: ErrorCode) -> None:
    """服务不可用可以重试；工具报告的失败不重试，模型会得到说明。"""
    notices = Notices()

    async def scenario() -> None:
        """直接调用一次工具实现。"""
        http = notices.downstream
        if respond:
            http = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
        implementation: McpTool[RuleQuery, Rules] = McpTool(
            lambda _: Client(streamable_http_client(f"{ADDRESS}/mcp", http_client=http)), tool
        )
        async with notices.simulator.router.lifespan_context(notices.simulator):
            with pytest.raises(AgentWeftError) as caught:
                await implementation(CONTEXT, RuleQuery())
        assert caught.value.code is code
        assert caught.value.retryable is (code is ErrorCode.UPSTREAM_UNAVAILABLE)

    asyncio.run(scenario())


def test_skills_need_the_file_tools() -> None:
    """只允许声明的工具时模型读不到 Skill 正文，应当立即报错，而不是悄悄失效。"""

    async def careless(run: Run, request: DraftRequest) -> Any:
        """同时传入 Skill 并关闭自带的工具。"""
        return await run_agent(run, replace(AGENT, only_declared=True), request.text, **TEAM_SKILLS)

    notices = Notices()
    catalog = notices.platform.catalog
    catalog.applications["notice.drafting"] = replace(
        catalog.applications["notice.drafting"], handler=careless, mode=Mode.INLINE
    )

    async def scenario() -> None:
        """执行一次。"""
        with pytest.raises(MisuseError, match="only_declared"):
            await (await notices.bench()).invoke(
                "notice-drafting", {"text": "周六停水"}, notices.principal()
            )

    asyncio.run(scenario())
