"""应用接口：说明、短请求与启动长任务。"""

import asyncio
import contextlib
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Header
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, JsonValue

from agentweft.contracts import AgentWeftError, EventKind, Principal
from agentweft.kernel.canonical import to_json
from agentweft.kernel.inline import Reply, invoke
from agentweft.kernel.publishing import Forwarder, Payload
from agentweft.server.backend import Backend, CurrentBackend, CurrentUser
from agentweft.server.protocol import InputBody, error_body, unexpected_body

router = APIRouter(prefix="/v1/apps/{instance}", tags=["应用"])


# 执行短请求的请求体。
class InvokeBody(BaseModel):
    # 应用输入，按应用的输入模型校验。
    input: JsonValue
    # 会话编号，由客户端生成；应用没有会话时忽略。
    session_id: UUID | None = None


@router.get("")
async def describe_app(instance: str, backend: CurrentBackend, user: CurrentUser) -> dict[str, Any]:
    """返回应用的执行方式与输入输出格式，供接入方生成表单或客户端。

    Args:
        instance: 应用实例编号。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        应用名称、执行方式、是否需要会话与格式。
    """
    application = (await backend.usable_instance(user, instance)).application
    return {
        "application": application.name,
        "mode": application.mode.value,
        "needs_session": application.session is not None,
        "input_schema": application.input.model_json_schema(),
        "output_schema": application.output.model_json_schema(),
    }


@router.post("/invoke")
async def invoke_app(
    instance: str, body: InvokeBody, backend: CurrentBackend, user: CurrentUser
) -> dict[str, Any]:
    """执行短请求，完成后一次返回。

    Args:
        instance: 应用实例编号。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        业务结果与用量。
    """
    reply = await invoke(backend.services, user, instance, body.input, session_id=body.session_id)
    return _content(reply)


@router.post("/stream", response_class=EventSourceResponse)
async def stream_app(
    instance: str, body: InvokeBody, backend: CurrentBackend, user: CurrentUser
) -> AsyncIterator[ServerSentEvent]:
    """执行短请求，以事件流返回进度、文字与结果。客户端断开时中止执行。

    Args:
        instance: 应用实例编号。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。

    Yields:
        事件；最后一条是成功或失败。
    """
    async with contextlib.aclosing(stream_events(backend, user, instance, body)) as events:
        async for kind, payload in events:
            yield ServerSentEvent(event=kind.value, data=payload)


async def stream_events(
    backend: Backend, user: Principal, instance: str, body: InvokeBody
) -> AsyncGenerator[tuple[EventKind, Payload]]:
    """执行短请求并逐条给出事件，提前关闭即中止执行。附加的路由用它转换成已有的流式格式。

    Args:
        backend: 接口依赖。
        user: 当前主体。
        instance: 应用实例编号。
        body: 请求体。

    Yields:
        事件类型与内容；最后一条是成功或失败。
    """
    # 客户端过慢时队列写满，业务代码会等待，不会无限占用内存。
    queue: asyncio.Queue[tuple[EventKind, Payload]] = asyncio.Queue(maxsize=100)

    async def forward(kind: EventKind, payload: Payload) -> None:
        """把事件放入队列。"""
        await queue.put((kind, payload))

    async def perform() -> None:
        """执行并写入终态事件。"""
        publisher = Forwarder(forward)
        try:
            reply = await invoke(
                backend.services,
                user,
                instance,
                body.input,
                session_id=body.session_id,
                publisher=publisher,
            )
            await forward(EventKind.SUCCEEDED, _content(reply))
        except AgentWeftError as error:
            await forward(EventKind.FAILED, error_body(error))
        except Exception as error:
            await forward(EventKind.FAILED, unexpected_body("流式短请求", error))

    work = asyncio.create_task(perform())
    # 无论执行怎样结束都关闭队列，调用方不会一直等待。
    work.add_done_callback(lambda _: queue.shutdown())
    try:
        with contextlib.suppress(asyncio.QueueShutDown):
            while True:
                yield await queue.get()
    finally:
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)


def _content(reply: Reply) -> dict[str, Any]:
    """生成成功响应的内容，流式与非流式相同。

    Args:
        reply: 短请求的结果。

    Returns:
        业务结果与用量。
    """
    return {"output": to_json(reply.output), "usage": dict(reply.usage)}


@router.post("/runs", status_code=202)
async def start_run(
    instance: str,
    body: InputBody,
    key: Annotated[str, Header(alias="Idempotency-Key", min_length=8, max_length=200)],
    backend: CurrentBackend,
    user: CurrentUser,
) -> dict[str, Any]:
    """启动长任务。相同的 `Idempotency-Key` 返回同一个任务。

    Args:
        instance: 应用实例编号。
        body: 请求体。
        key: 请求键。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        任务编号，以及是否新建。
    """
    ticket = await backend.services.admission.accept(user, instance, body.input, request_key=key)
    return {"run_id": str(ticket.run_id), "created": ticket.created}
