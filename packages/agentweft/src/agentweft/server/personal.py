"""个人内容：Skill 与对回答的反馈。"""

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from agentweft.contracts import Principal
from agentweft.kernel.canonical import digest
from agentweft.kernel.errors import not_found
from agentweft.server.backend import Backend, CurrentBackend, CurrentUser
from agentweft.storage.sessions import save_feedback

router = APIRouter(prefix="/v1/apps/{instance}", tags=["个人内容"])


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


async def _require_skills(backend: Backend, user: Principal, instance: str) -> None:
    """确认应用启用了个人 Skill。

    Args:
        backend: 接口依赖。
        user: 当前主体。
        instance: 应用实例编号。
    """
    application = (await backend.usable_instance(user, instance)).application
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
    await backend.usable_instance(user, instance)
    await save_feedback(
        backend.database,
        user,
        instance,
        trace_id=body.trace_id,
        rating=body.rating,
        reason=body.reason,
    )
