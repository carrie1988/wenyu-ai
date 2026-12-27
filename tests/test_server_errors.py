"""接口遇到意外错误与越界内容时，仍返回统一的错误正文，不会一直等待或泄露细节。"""

import asyncio
from typing import Any

import pytest

from agentweft.contracts import Mode, Run
from tests.small import Dsn, Text, application, running
from tests.telemetry import Observed


async def _echo(run: Run, data: Text) -> Text:
    """原样返回输入。

    Args:
        run: 运行接口。
        data: 输入。

    Returns:
        输入。
    """
    return data


async def _await_cancelled(run: Run, data: Text) -> Text:
    """取消子任务后又等待它，这是业务代码中常见的疏漏。

    Args:
        run: 运行接口。
        data: 输入。

    Returns:
        不会返回。
    """
    child = asyncio.create_task(asyncio.sleep(60))
    await asyncio.sleep(0)
    child.cancel()
    await child
    return data


def test_unexpected_error_uses_the_common_format(
    dsn: Dsn, monkeypatch: pytest.MonkeyPatch, observed: Observed
) -> None:
    """平台自身出错时返回统一正文与链路编号，不含细节；任意请求方法不会产生新的指标标签。"""

    async def scenario() -> None:
        """让接口内部抛出意外错误。"""
        async with (
            running(dsn, application("echo", _echo, Mode.INLINE)) as stack,
            stack.client("alice") as client,
        ):
            app: Any = stack.transport.app

            def broken(*_: Any) -> Any:
                """模拟平台代码中的缺陷。"""
                raise RuntimeError("内部机密")

            monkeypatch.setattr(app.state.backend.services.directory, "find", broken)
            reply = await client.post("/v1/apps/echo/invoke", json={"input": {}})
            error = reply.json()["error"]
            assert (reply.status_code, error["code"]) == (500, "internal")
            assert error["trace_id"] == reply.headers["X-Trace-Id"]
            assert "内部机密" not in reply.text
            assert (await client.request("X" * 50, "/healthz")).status_code == 405

    asyncio.run(scenario())
    labels = [label for label, _ in observed.points("agentweft.operation.duration")]
    methods = {item["name"] for item in labels if item["operation"] == "request"}
    assert "_OTHER" in methods
    assert "X" * 50 not in methods


def test_waiting_for_a_cancelled_child_is_reported(dsn: Dsn) -> None:
    """业务代码等待了已取消的子任务时，短请求、流式响应与长任务都明确失败，不会挂起。"""
    applications = (
        application("short", _await_cancelled, Mode.INLINE),
        application("long", _await_cancelled),
    )

    async def scenario() -> None:
        """用三种方式各执行一次。"""
        async with running(dsn, *applications) as stack, stack.client("alice") as client:
            plain = await client.post("/v1/apps/short/invoke", json={"input": {}})
            assert "CancelledError" in plain.json()["error"]["message"]
            streamed = await client.post("/v1/apps/short/stream", json={"input": {}})
            assert "event: run.failed" in streamed.text
            done = await stack.wait("alice", await stack.start("alice", "long", {}), "failed")
            assert "CancelledError" in done["error"]["message"]

    asyncio.run(scenario())


def test_content_out_of_bounds_is_rejected_not_an_internal_error(dsn: Dsn) -> None:
    """超长、含空字符或引用不存在版本的内容返回 4xx，说明是调用方的问题。"""

    async def scenario() -> None:
        """依次提交几种不能保存的内容。"""
        applications = (
            application("skilled", _echo, Mode.INLINE, skills=True),
            application("long", _echo),
        )
        async with running(dsn, *applications) as stack, stack.client("alice") as client:
            skill = "/v1/apps/skilled/skills/brief"
            for document in ("汉" * 11_000, "a\x00b"):
                reply = await client.put(skill, json={"document": document, "generation": 0})
                assert (reply.status_code, reply.json()["error"]["code"]) == (422, "invalid_input")
            await client.put(skill, json={"document": "正文", "generation": 0})
            missing = await client.post(
                f"{skill}/activation", json={"revision": 99, "generation": 1}
            )
            assert missing.status_code == 404
            refused = await client.post(
                "/v1/apps/long/runs",
                json={"input": {"text": "a\x00b"}},
                headers={"Idempotency-Key": "with-nul-1"},
            )
            assert refused.status_code == 422
            assert "$.text" in refused.json()["error"]["message"]

    asyncio.run(scenario())
