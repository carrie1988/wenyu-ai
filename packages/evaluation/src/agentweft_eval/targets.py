"""通过网络调用被测系统：AgentWeft 接口，或任意 HTTP 接口（例如旧系统）。"""

import asyncio
from collections.abc import Callable, Mapping
from typing import Any, Protocol
from uuid import uuid4

import httpx2
from opentelemetry import propagate
from pydantic import JsonValue

from agentweft_eval.dataset import Case
from agentweft_eval.tracing import StepRecorder
from agentweft_eval.trials import Answer, Response, Usage


class Unreachable(Exception):
    """没有连上被测系统，请求没有被处理。记为环境问题，可以重跑。"""


class Target(Protocol):
    """调用被测系统的方式。必须能被并发调用。"""

    async def ask(self, case: Case, key: str) -> Response:
        """执行一个用例。时限由执行器控制，超时会取消本次调用。

        Args:
            case: 用例。实现只能使用 `input`，不得把标注发给被测系统。
            key: 本次执行的稳定标识，可用作幂等键。

        Returns:
            响应。

        Raises:
            Unreachable: 没有连上被测系统。
        """
        ...


async def request(
    client: httpx2.AsyncClient, method: str, url: str, **options: Any
) -> httpx2.Response:
    """发送一次请求，带上当前链路，并区分“没有连上”与“对方报错”。

    Args:
        client: HTTP 客户端。
        method: 请求方法。
        url: 地址。
        options: httpx2 的其他参数。

    Returns:
        响应，不检查状态码。

    Raises:
        Unreachable: 没有建立连接，或中途断开。
    """
    headers = dict(options.pop("headers", {}))
    propagate.inject(headers)
    try:
        return await client.request(method, url, headers=headers, **options)
    except httpx2.TimeoutException as error:
        raise TimeoutError from error
    except httpx2.TransportError as error:
        raise Unreachable from error


class AgentWeftTarget:
    """通过 HTTP 接口调用一个应用实例。短请求与长任务都支持。

    Attributes:
        client: 指向接口服务的客户端，已带身份凭据，不要设置比执行时限更短的超时。
        instance: 应用实例编号。
        durable: 是否为长任务。
        poll_s: 查询长任务结果的间隔，单位秒。
        recorder: 步骤采集器；平台与评测在同一进程中运行时才能采集，None 表示不采集。
    """

    def __init__(
        self,
        client: httpx2.AsyncClient,
        instance: str,
        *,
        durable: bool = False,
        poll_s: float = 0.5,
        recorder: StepRecorder | None = None,
    ) -> None:
        """绑定接口与实例。

        Args:
            client: HTTP 客户端。
            instance: 应用实例编号。
            durable: 是否为长任务。
            poll_s: 查询间隔，单位秒。
            recorder: 步骤采集器，配合 `agentweft.testing.Stack` 使用。
        """
        self.client = client
        self.instance = instance
        self.durable = durable
        self.poll_s = poll_s
        self.recorder = recorder

    async def ask(self, case: Case, key: str) -> Response:
        """执行一个用例。

        Args:
            case: 用例。
            key: 稳定标识。

        Returns:
            响应。
        """
        if self.recorder is None:
            return await self._ask(case, key)
        with self.recorder.record() as recording:
            response = await self._ask(case, key)
        return recording.attach(response)

    async def _ask(self, case: Case, key: str) -> Response:
        """发送请求，长任务等到结束。

        Args:
            case: 用例。
            key: 稳定标识。

        Returns:
            响应。
        """
        body, base = {"input": case.input}, f"/v1/apps/{self.instance}"
        if not self.durable:
            # 每次使用新的会话，用例之间互不影响；应用没有会话时会忽略它。
            conversation = {**body, "session_id": str(uuid4())}
            reply = await request(self.client, "POST", f"{base}/invoke", json=conversation)
            return _read_reply(reply)
        headers = {"Idempotency-Key": key}
        accepted = await request(self.client, "POST", f"{base}/runs", json=body, headers=headers)
        if accepted.status_code != 202:
            return _read_reply(accepted)
        while True:
            reply = await request(self.client, "GET", f"/v1/runs/{accepted.json()['run_id']}")
            if reply.status_code != 200:
                return _read_reply(reply)
            run = reply.json()
            if run["finished_at"] is not None:
                return _read_run(run)
            await asyncio.sleep(self.poll_s)


def _read_reply(reply: httpx2.Response) -> Response:
    """读取短请求的响应，或任意接口的错误。

    Args:
        reply: HTTP 响应。

    Returns:
        响应。
    """
    trace = reply.headers.get("X-Trace-Id")
    try:
        body = reply.json()
    except ValueError:
        body = {}
    if reply.is_success:
        answer = Answer(output=body.get("output"))
        return Response("completed", answer, _read_usage(body.get("usage")), trace)
    error = body.get("error") or {"code": f"http_{reply.status_code}"}
    return Response("system_error", Answer(error=error), trace_id=trace)


def _read_run(run: Mapping[str, Any]) -> Response:
    """读取已结束的长任务。

    Args:
        run: 任务内容。

    Returns:
        响应。
    """
    succeeded = run["state"] == "succeeded"
    error = None if succeeded else run["error"] or {"code": run["state"]}
    return Response(
        "completed" if succeeded else "system_error",
        Answer(output=run["output"], error=error),
        _read_usage(run["usage"]),
        run["trace_id"],
    )


def _read_usage(used: Mapping[str, Any] | None) -> Usage:
    """读取平台报告的用量。

    Args:
        used: 用量；没有时为 None。

    Returns:
        令牌用量；模型服务有一次没有报告时为未知，避免低估。
    """
    if not used or used.get("unreported_calls"):
        return Usage()
    return Usage(input_tokens=used.get("input_tokens"), output_tokens=used.get("output_tokens"))


class HttpTarget:
    """调用任意 HTTP 接口，用于旧系统或第三方系统。

    Attributes:
        client: HTTP 客户端，已带凭据。
        path: 接口路径。
        encode: 把用例输入转换成请求正文。
        decode: 从响应正文中取出业务结果与用量。
    """

    def __init__(
        self,
        client: httpx2.AsyncClient,
        path: str,
        encode: Callable[[JsonValue], JsonValue],
        decode: Callable[[Any], tuple[JsonValue, Usage]],
    ) -> None:
        """绑定接口与转换函数。

        Args:
            client: HTTP 客户端。
            path: 接口路径。
            encode: 请求转换。
            decode: 响应转换。
        """
        self.client = client
        self.path = path
        self.encode = encode
        self.decode = decode

    async def ask(self, case: Case, key: str) -> Response:
        """执行一个用例。

        Args:
            case: 用例。
            key: 稳定标识，本实现不使用。

        Returns:
            响应。响应内容不能按 `decode` 解析时记为系统报错。
        """
        reply = await request(self.client, "POST", self.path, json=self.encode(case.input))
        if not reply.is_success:
            return _read_reply(reply)
        try:
            output, usage = self.decode(reply.json())
        except ValueError, LookupError, TypeError:
            return Response("system_error", Answer(error={"code": "invalid_response"}))
        return Response("completed", Answer(output=output), usage, reply.headers.get("X-Trace-Id"))
