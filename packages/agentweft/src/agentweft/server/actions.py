"""写动作与审批接口。"""

from typing import Any
from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel, Field, JsonValue

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from agentweft.kernel.admission import parse_model
from agentweft.kernel.canonical import to_json
from agentweft.kernel.errors import not_found
from agentweft.kernel.telemetry import trace_id
from agentweft.server.backend import OPERATE, CurrentBackend, CurrentUser

router = APIRouter(prefix="/v1", tags=["写动作与审批"])


# 审批决定的请求体。
class DecisionBody(BaseModel):
    # 是否批准。
    approve: bool
    # 审批人看到的参数摘要，来自审批列表。与当前内容不一致时拒绝。
    params_digest: str


# 处理转人工动作的请求体。
class ResolutionBody(BaseModel):
    # 确认已生效时填写下游回执；None 表示确认没有生效。
    receipt: JsonValue = None
    # 判断依据，写入审计记录。
    evidence: str = Field(min_length=1, max_length=2000)


@router.get("/approvals")
async def pending_approvals(backend: CurrentBackend, user: CurrentUser) -> list[dict[str, Any]]:
    """列出等待当前主体审批的写动作。

    Args:
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        参数内容、摘要与到期时间。
    """
    roles = sorted(await backend.services.access.permissions(user))
    return await backend.approvals.pending(user.tenant_id, roles)


@router.post("/approvals/{approval_id}/decision", status_code=204)
async def decide(
    approval_id: UUID, body: DecisionBody, backend: CurrentBackend, user: CurrentUser
) -> None:
    """批准或拒绝。必须带回所见参数的摘要。

    Args:
        approval_id: 审批编号。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。
    """
    role = await backend.approvals.role(user.tenant_id, approval_id)
    if role is None or role not in await backend.services.access.permissions(user, fresh=True):
        raise not_found("审批")
    await backend.approvals.decide(user, approval_id, body.approve, body.params_digest)


@router.get("/actions/{action_id}")
async def get_action(action_id: UUID, backend: CurrentBackend, user: CurrentUser) -> dict[str, Any]:
    """查询写动作的状态、回执与审计记录。

    Args:
        action_id: 动作编号。
        backend: 接口依赖。
        user: 当前主体。

    Returns:
        动作内容。
    """
    record = await backend.visible_action(user, action_id)
    return {
        "action_id": str(record.action_id),
        "run_id": str(record.run_id) if record.run_id else None,
        "operation": record.operation,
        "state": record.state.value,
        "attempts": record.attempts,
        "trace_id": trace_id(record.trace_parent),
        "params": record.params,
        "receipt": record.receipt,
        "error": record.error,
        "history": await backend.services.actions.history(user.tenant_id, action_id),
    }


@router.post("/actions/{action_id}/resolution", status_code=204)
async def resolve_action(
    action_id: UUID, body: ResolutionBody, backend: CurrentBackend, user: CurrentUser
) -> None:
    """处理转人工的写动作。需要运维权限，并写明依据。

    Args:
        action_id: 动作编号。
        body: 请求体。
        backend: 接口依赖。
        user: 当前主体。
    """
    await backend.services.access.require(user, OPERATE, fresh=True)
    record = await backend.visible_action(user, action_id)
    receipt = body.receipt
    if receipt is not None:
        application = backend.services.directory.find(
            user.tenant_id, record.instance_id
        ).application
        declared = {item.name: item for item in application.actions}.get(record.operation)
        if declared is None:
            raise AgentWeftError(
                ErrorCode.UNSUPPORTED, "当前版本已没有该写动作", phase=Phase.ADMISSION
            )
        receipt = to_json(parse_model(declared.receipt, receipt))
    await backend.services.actions.resolve(user, action_id, receipt, body.evidence)
