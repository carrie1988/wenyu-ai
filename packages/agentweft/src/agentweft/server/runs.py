"""长任务接口：查询、事件续读、补充输入与取消。"""

import contextlib
from collections.abc import AsyncIterator
from typing import Annotated, Any
from uuid import UUID

import jsonschema
from fastapi import APIRouter, Depends, Header
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, JsonValue

from agentweft.contracts import AgentWeftError, ErrorCode, Phase, Principal
from agentweft.kernel.errors import not_found
from agentweft.kernel.telemetry import trace_id
from agentweft.server.backend import Backend, CurrentBackend, CurrentUser
from agentweft.storage.runs import RunView

router = APIRouter(prefix="/v1/runs/{run_id}", tags=["长任务"])


# 补充输入的请求体。
class AnswerBody(BaseModel):
    # 输入内容，按等待条件中的格式校验。
    value: JsonValue


@router.get("")
async def get_run(run_id: UUID, backend: CurrentBackend, user: CurrentUser) -> dict[str, Any]:
    """查询任务的状态、等待条件、用量与结果。

    Args:
        run_id: 任务编号。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        任务内容。
    """
    view = await backend.visible_run(user, run_id)
    return {
        "run_id": str(view.run_id),
        "instance": view.instance_id,
        "release": view.release_id,
        "state": view.state,
        "trace_id": trace_id(view.trace_parent),
        "waits": view.waits,
        "usage": view.usage,
        "output": view.output,
        "error": view.error,
        "created_at": view.created_at,
        "finished_at": view.finished_at,
    }


async def _followable_run(run_id: UUID, backend: CurrentBackend, user: CurrentUser) -> RunView:
    """在开始输出之前确认可以订阅，使错误以正常的状态码返回。

    Args:
        run_id: 任务编号。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        任务内容。
    """
    view = await backend.visible_run(user, run_id)
    await _require_access(backend, user, view.instance_id)
    return view


async def _require_access(backend: Backend, user: Principal, instance: str) -> None:
    """确认主体仍有权使用该应用。

    Args:
        backend: 接口依赖。
        user: 当前主体。
        instance: 应用实例编号。
    """
    application = backend.services.directory.find(user.tenant_id, instance).application
    await backend.services.access.require(user, application.permission)


@router.get("/events", response_class=EventSourceResponse)
async def follow_run(
    view: Annotated[RunView, Depends(_followable_run)],
    backend: CurrentBackend,
    user: CurrentUser,
    last_event_id: Annotated[int, Header(ge=0)] = 0,
) -> AsyncIterator[ServerSentEvent]:
    """订阅任务事件。断线后带上 `Last-Event-ID` 续读；期间撤销权限会结束订阅。

    Args:
        view: 要订阅的任务。
        backend: 接口依赖。
        user: 当前主体。
        last_event_id: 已收到的最后一个序号。

    Yields:
        事件，序号连续。
    """
    feed = backend.services.feed.follow(user.tenant_id, view.run_id, last_event_id)
    async with contextlib.aclosing(feed) as events:
        async for event in events:
            if event is not None:
                yield ServerSentEvent(event=event.kind, data=event.payload, id=str(event.seq))
                continue
            try:
                await _require_access(backend, user, view.instance_id)
            except AgentWeftError:
                return


@router.post("/inputs/{wait_id}", status_code=204)
async def answer_run(
    run_id: UUID, wait_id: str, body: AnswerBody, backend: CurrentBackend, user: CurrentUser
) -> None:
    """提交任务正在等待的输入。重复提交返回 409。

    Args:
        run_id: 任务编号。
        wait_id: 等待编号。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。
    """
    view = await backend.services.views.get(user.tenant_id, run_id)
    if view is None:
        raise not_found("任务")
    expected = {item["wait_id"]: item["detail"] for item in view.waits if item["kind"] == "input"}
    detail = expected.get(wait_id, {})
    if role := detail.get("role"):
        await backend.services.access.require(user, role, fresh=True)
    elif view.subject_id != user.subject_id:
        raise not_found("任务")
    if not detail:
        raise AgentWeftError(ErrorCode.CONFLICT, "任务没有在等待这项输入", phase=Phase.ADMISSION)
    validator = jsonschema.Draft202012Validator(detail["schema"])
    problems = [item.json_path for item in validator.iter_errors(body.value)]
    if problems:
        raise AgentWeftError(
            ErrorCode.INVALID_INPUT,
            f"输入不符合要求的格式: {', '.join(problems)}",
            phase=Phase.ADMISSION,
        )
    await backend.services.views.answer(user.tenant_id, run_id, wait_id, body.value)


@router.post("/cancel")
async def cancel_run(run_id: UUID, backend: CurrentBackend, user: CurrentUser) -> dict[str, str]:
    """取消任务。尚未执行的写动作一并取消，已经发出的继续对账。

    Args:
        run_id: 任务编号。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        任务的当前状态。
    """
    view = await backend.visible_run(user, run_id)
    if view.finished_at is not None:
        raise AgentWeftError(ErrorCode.CONFLICT, "任务已经结束", phase=Phase.ADMISSION)
    return {"state": await backend.services.views.cancel(user, run_id)}
