"""模拟器自身的正确性。它是故障测试的依据，因此先证明它按约定产生或不产生写入。"""

import asyncio
import json
from collections.abc import Awaitable, Callable

import httpx2
import pytest

from downstream_sim.app import create_app
from downstream_sim.faults import LATE_COMMIT_DELAY_S

# 一条合法记录。
RECORD = {"title": "测试", "body": "内容"}


def with_client(scenario: Callable[[httpx2.AsyncClient], Awaitable[None]]) -> None:
    """用进程内传输运行一个场景，不占用端口。

    Args:
        scenario: 使用客户端的异步场景。
    """

    async def main() -> None:
        """创建客户端并执行场景。"""
        transport = httpx2.ASGITransport(app=create_app())
        async with httpx2.AsyncClient(transport=transport, base_url="http://sim") as client:
            await scenario(client)

    asyncio.run(main())


async def write(client: httpx2.AsyncClient, key: str, fault: str | None = None) -> httpx2.Response:
    """写入一条记录。

    Args:
        client: 客户端。
        key: 幂等键。
        fault: 本次使用的故障。

    Returns:
        响应。
    """
    if fault:
        await client.put("/_sim/behaviour", json={"faults": [fault]})
    return await client.post("/records", json=RECORD, headers={"Idempotency-Key": key})


async def written(client: httpx2.AsyncClient) -> int:
    """统计实际写入次数。

    Args:
        client: 客户端。

    Returns:
        次数。
    """
    return len((await client.get("/_sim/records")).json())


@pytest.mark.parametrize(
    ("fault", "status", "effects"),
    [
        ("none", 201, 1),
        ("reject", 422, 0),
        ("busy", 503, 0),
        ("dropped", 504, 0),
        ("lost_response", 504, 1),
        ("invalid_body", 201, 1),
    ],
)
def test_faults_have_documented_effects(fault: str, status: int, effects: int) -> None:
    """每种故障的状态码与实际写入次数符合说明，之后用同一个键重发只写入一次。"""

    async def scenario(client: httpx2.AsyncClient) -> None:
        """带故障提交一次，再正常重发。"""
        assert (await write(client, "action-0001", fault)).status_code == status
        assert await written(client) == effects
        assert (await write(client, "action-0001")).status_code == 201
        assert await written(client) == 1

    with_client(scenario)


def test_late_commit_is_invisible_until_settled() -> None:
    """延迟生效期间查不到结果，等待后才能查到。过早判定“未生效”会造成重复写入。"""

    async def scenario(client: httpx2.AsyncClient) -> None:
        """注入延迟生效，在前后两个时刻各查一次。"""
        assert (await write(client, "action-0002", "late_commit")).status_code == 504
        assert (await client.get("/records/by-key/action-0002")).status_code == 404
        await asyncio.sleep(LATE_COMMIT_DELAY_S * 1.5)
        assert (await client.get("/records/by-key/action-0002")).status_code == 200

    with_client(scenario)


def test_downstream_without_idempotency_writes_twice() -> None:
    """关闭幂等后，同一个键会重复写入，用来证明框架没有依赖不存在的能力。"""

    async def scenario(client: httpx2.AsyncClient) -> None:
        """同一个键提交两次。"""
        await client.put("/_sim/behaviour", json={"keyed": False})
        for _ in range(2):
            await write(client, "action-0003")
        assert await written(client) == 2

    with_client(scenario)


def test_model_echoes_question_and_fills_requested_format() -> None:
    """模型模拟器回显用户输入，流式给出用量；要求结构化输出时返回符合格式的内容。"""

    async def scenario(client: httpx2.AsyncClient) -> None:
        """分别用三种方式调用。"""
        body = {"model": "sim", "messages": [{"role": "user", "content": "你好"}]}
        plain = (await client.post("/v1/chat/completions", json=body)).json()
        assert "你好" in plain["choices"][0]["message"]["content"]
        stream = await client.post("/v1/chat/completions", json={**body, "stream": True})
        assert '"usage"' in stream.text
        assert stream.text.endswith("data: [DONE]\n\n")
        schema = {"type": "object", "properties": {"count": {"type": "integer"}}}
        wanted = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
        shaped = await client.post("/v1/chat/completions", json={**body, "response_format": wanted})
        assert json.loads(shaped.json()["choices"][0]["message"]["content"]) == {"count": 1}

    with_client(scenario)


@pytest.mark.parametrize(("host", "status"), [("127.0.0.1", 421), ("0.0.0.0", 200)])  # noqa: S104
def test_rules_service_accepts_other_hosts_only_when_listening_on_network(
    host: str, status: int
) -> None:
    """默认拒绝以其他主机名访问 MCP 服务；监听全部地址时，集群内的其他组件可以访问。"""

    async def main() -> None:
        """以集群内的服务名发送一次初始化请求。"""
        app = create_app(host)
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        }
        transport = httpx2.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(transport=transport, base_url="http://downstream:8710") as client,
        ):
            headers = {"Accept": "application/json, text/event-stream"}
            response = await client.post("/mcp", json=request, headers=headers)
        assert response.status_code == status

    asyncio.run(main())
