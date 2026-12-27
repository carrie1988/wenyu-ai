"""自主节点：只能使用声明的工具，写入只能提案，预算与权限始终由内核控制。"""

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest

from agentweft.contracts import ModelReply, ToolCallRequest
from agentweft.testing import call_tool
from tests.notices import Notices

# 由角色得出连接串的函数。
type Dsn = Callable[[str], str]
# 助理的最终答复。
FINISH = call_tool("Conclusion", reply="完成")


def assist(dsn: Dsn, *steps: Any, always: Any = None) -> tuple[dict[str, Any], Notices]:
    """执行一次助理任务。

    Args:
        dsn: 由角色得出连接串。
        steps: 模型依次给出的回复。
        always: 之后一直使用的回复。

    Returns:
        已结束的任务与示例环境。
    """

    async def scenario() -> tuple[dict[str, Any], Notices]:
        """启动并等待结束。"""
        notices = Notices(*steps, always=always)
        async with notices.stack(dsn) as stack:
            run_id = await stack.start("alice", "notice-assistant", {"text": "发一份公告"})
            return await stack.wait("alice", run_id), notices

    return asyncio.run(scenario())


def test_agent_can_only_propose_a_write(dsn: Dsn) -> None:
    """Agent 看到的工具恰好是声明的工具；提交公告后只得到“尚未执行”的凭证，下游没有收到请求。"""
    run, notices = assist(dsn, call_tool("notice.publish.v1", title="演练", body="周五"), FINISH)
    assert run["state"] == "succeeded"
    assert len(run["output"]["proposed"]) == 1
    tools: Any = notices.model.requests[0].tools
    names = {tool["function"]["name"] for tool in tools}
    assert names == {"articles_search_v1", "notice_publish_v1", "Conclusion"}
    told = json.dumps(notices.model.requests[1].messages[-1], ensure_ascii=False)
    assert "尚未执行" in told
    assert asyncio.run(notices.written()) == []


@pytest.mark.parametrize(
    ("mistake", "explanation"),
    [
        (ModelReply("", (ToolCallRequest("c", "articles_search_v1", "{不是"),), 10, 5), "JSON"),
        (call_tool("notice.publish.v1", title="缺少正文"), "body"),
        # 上游默认附带、已经关闭的工具，以及不存在的工具。
        (call_tool("write_file", file_path="/a", content="b"), "没有名为 write_file 的工具"),
        (call_tool("delete_everything"), "没有名为 delete_everything 的工具"),
        ("我已经处理好了", "必须通过调用工具"),
        (call_tool("Conclusion", other="缺少答复"), "reply"),
    ],
)
def test_mistakes_are_explained_to_the_model(dsn: Dsn, mistake: Any, explanation: str) -> None:
    """工具调用无效时，模型得到具体原因并可以改正；期间没有登记任何写动作。"""
    run, notices = assist(dsn, mistake, FINISH)
    assert run["state"] == "succeeded"
    assert run["output"]["proposed"] == []
    told = str(notices.model.requests[1].messages[-1]["content"])
    assert explanation in told
    # 不向模型透露已关闭的工具。
    assert "execute" not in told


def test_model_that_never_corrects_itself_fails(dsn: Dsn) -> None:
    """三次都没有给出有效调用时任务失败。"""
    run, notices = assist(dsn, always="我不会调用工具")
    assert (run["state"], run["error"]["code"]) == ("failed", "upstream_invalid")
    assert len(notices.model.requests) == 3


def test_endless_agent_is_stopped_by_its_budget(dsn: Dsn) -> None:
    """模型反复调用工具时，达到次数上限后任务失败，不会一直运行。"""
    run, notices = assist(dsn, always=call_tool("articles.search.v1", keyword="开放"))
    assert run["state"] == "failed"
    assert run["error"]["code"] == "budget_exhausted"
    assert run["usage"]["tool_calls"] <= 10
    assert len(notices.model.requests) <= 11


def test_missing_permission_stops_the_agent(dsn: Dsn) -> None:
    """没有工具权限时任务以“无权限”结束，而不是让模型自行绕过。"""

    async def scenario() -> dict[str, Any]:
        """bob 可以使用应用，但不能查资料。"""
        notices = Notices(call_tool("articles.search.v1", keyword="开放"), FINISH)
        async with notices.stack(dsn) as stack:
            run_id = await stack.start("bob", "notice-assistant", {"text": "查资料"})
            return await stack.wait("bob", run_id)

    run = asyncio.run(scenario())
    assert (run["state"], run["error"]["code"]) == ("failed", "forbidden")
