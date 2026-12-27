"""应用接口：短请求、启动长任务、工具网关、个人 Skill 与用户反馈。"""

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Header
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field, JsonValue

from agentweft.contracts import (
    AgentWeftError,
    ErrorCode,
    EventKind,
    Phase,
    Principal,
)
from agentweft.kernel.admission import parse_model
from agentweft.kernel.canonical import digest, to_json
from agentweft.kernel.errors import not_found
from agentweft.kernel.inline import Reply, invoke
from agentweft.kernel.limits import Meter
from agentweft.kernel.proposals import propose
from agentweft.kernel.publishing import Forwarder, Payload
from agentweft.kernel.telemetry import log_failure
from agentweft.kernel.tools import Caller
from agentweft.server.backend import Backend, CurrentBackend, CurrentUser
from agentweft.server.protocol import error_body
from agentweft.storage.sessions import save_feedback

router = APIRouter(prefix="/v1/apps/{instance}", tags=["应用"])


# 执行短请求的请求体。
class InvokeBody(BaseModel):
    # 应用输入，按应用的输入模型校验。
    input: JsonValue
    # 会话编号，由客户端生成；应用没有会话时忽略。
    session_id: UUID | None = None


# 只含输入的请求体。
class InputBody(BaseModel):
    # 输入，按对应的输入模型校验。
    input: JsonValue


# 工具网关提交写动作的请求体。
class ProposeBody(BaseModel):
    # 写动作名称。
    action: str
    # 参数，按写动作的参数模型校验。
    input: JsonValue


# 保存 Skill 的请求体。
class SkillBody(BaseModel):
    # 正文，纯文本，不超过 32 KB。
    document: str = Field(min_length=1, max_length=32_768)
    # 读取时的代次，新建为 0。
    generation: int = Field(ge=0)


# 启用、回滚或停用 Skill 的请求体。
class ActivationBody(BaseModel):
    # 要启用的版本；None 表示停用。
    revision: int | None
    # 读取时的代次。
    generation: int = Field(ge=1)


# 用户反馈的请求体。
class FeedbackBody(BaseModel):
    # 该次回答的链路编号，来自响应头 `X-Trace-Id`。
    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    # 1 为有用，-1 为无用。
    rating: Literal[1, -1]
    # 原因，可以为空。
    reason: str = Field(default="", max_length=2000)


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
    application = backend.services.directory.find(user.tenant_id, instance).application
    await backend.services.access.require(user, application.permission)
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
    # 客户端过慢时队列写满，业务代码会等待，不会无限占用内存。
    queue: asyncio.Queue[ServerSentEvent | None] = asyncio.Queue(maxsize=100)

    async def forward(kind: EventKind, payload: Payload) -> None:
        """把业务事件放入队列。"""
        await queue.put(ServerSentEvent(event=kind.value, data=payload))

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
            log_failure("流式短请求", error)
            problem = AgentWeftError(ErrorCode.INTERNAL, "平台内部错误", phase=Phase.RESULT)
            await forward(EventKind.FAILED, error_body(problem))
        await queue.put(None)

    work = asyncio.create_task(perform())
    try:
        while (event := await queue.get()) is not None:
            yield event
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
    ticket = await backend.services.admission.accept(user, instance, body.input, key)
    return {"run_id": str(ticket.run_id), "created": ticket.created}


async def _gateway_caller(backend: Backend, user: Principal, instance: str) -> Caller:
    """为工具网关的一次调用创建调用方。每次调用单独计算预算。

    Args:
        backend: 接口依赖。
        user: 当前主体。
        instance: 应用实例编号。

    Returns:
        调用方。
    """
    resolved = backend.services.directory.find(user.tenant_id, instance)
    await backend.services.access.require(user, resolved.application.permission)
    return Caller(user, resolved, Meter(resolved.application.budget))


@router.post("/tools/{tool}/call")
async def call_tool(
    instance: str, tool: str, body: InputBody, backend: CurrentBackend, user: CurrentUser
) -> dict[str, Any]:
    """调用应用清单中的只读工具，供外部编排系统使用。

    Args:
        instance: 应用实例编号。
        tool: 工具名称。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        工具输出。
    """
    caller = await _gateway_caller(backend, user, instance)
    declared = {item.name: item for item in caller.instance.application.tools}.get(tool)
    if declared is None:
        raise not_found("工具")
    data = parse_model(declared.input, body.input)
    return {"output": to_json(await backend.services.tools.call(caller, declared, data))}


@router.post("/actions", status_code=202)
async def propose_action(
    instance: str, body: ProposeBody, backend: CurrentBackend, user: CurrentUser
) -> dict[str, Any]:
    """提交应用清单中的写动作，供外部编排系统使用。返回受理结果，不表示已经执行。

    Args:
        instance: 应用实例编号。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        动作编号与当前状态。
    """
    caller = await _gateway_caller(backend, user, instance)
    declared = {item.name: item for item in caller.instance.application.actions}.get(body.action)
    if declared is None:
        raise not_found("写动作")
    data = parse_model(declared.input, body.input)
    ticket = await propose(backend.services, caller, declared, data, lease=None)
    return {
        "action_id": str(ticket.action_id),
        "state": ticket.state.value,
        "created": ticket.created,
    }


async def _require_skills(backend: Backend, user: Principal, instance: str) -> None:
    """确认应用启用了个人 Skill。

    Args:
        backend: 接口依赖。
        user: 当前主体。
        instance: 应用实例编号。
    """
    application = backend.services.directory.find(user.tenant_id, instance).application
    await backend.services.access.require(user, application.permission)
    if not application.skills:
        raise not_found("Skill 功能")


@router.get("/skills")
async def list_skills(
    instance: str, backend: CurrentBackend, user: CurrentUser
) -> list[dict[str, Any]]:
    """列出自己的 Skill。

    Args:
        instance: 应用实例编号。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        名称、代次与启用的版本。
    """
    await _require_skills(backend, user, instance)
    return [
        {
            "name": entry.name,
            "generation": entry.generation,
            "active_revision": entry.active_revision,
        }
        for entry in await backend.services.skills.entries(user, instance)
    ]


@router.put("/skills/{name}")
async def save_skill(
    instance: str, name: str, body: SkillBody, backend: CurrentBackend, user: CurrentUser
) -> dict[str, int]:
    """保存一个新版本，不改变启用状态。

    Args:
        instance: 应用实例编号。
        name: Skill 名称。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        新版本号。
    """
    await _require_skills(backend, user, instance)
    revision = await backend.services.skills.save(
        user, instance, name, body.generation, body.document, digest(body.document)
    )
    return {"revision": revision}


@router.post("/skills/{name}/activation")
async def activate_skill(
    instance: str, name: str, body: ActivationBody, backend: CurrentBackend, user: CurrentUser
) -> dict[str, int]:
    """启用、回滚或停用一个 Skill。

    Args:
        instance: 应用实例编号。
        name: Skill 名称。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        新的代次。
    """
    await _require_skills(backend, user, instance)
    generation = await backend.services.skills.activate(
        user, instance, name, body.generation, body.revision
    )
    return {"generation": generation}


@router.post("/feedback", status_code=204)
async def give_feedback(
    instance: str, body: FeedbackBody, backend: CurrentBackend, user: CurrentUser
) -> None:
    """保存用户对一次回答的反馈。

    Args:
        instance: 应用实例编号。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。
    """
    application = backend.services.directory.find(user.tenant_id, instance).application
    await backend.services.access.require(user, application.permission)
    await save_feedback(
        backend.database,
        user,
        instance,
        trace_id=body.trace_id,
        rating=body.rating,
        reason=body.reason,
    )
