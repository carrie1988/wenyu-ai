"""登记写入意图与读取回执。长任务和工具网关共用。"""

from typing import Any

from pydantic import BaseModel, JsonValue

from agentweft.contracts import (
    Action,
    ActionState,
    ActionTicket,
    AgentWeftError,
    ApprovalMode,
    ApprovalPolicy,
    ErrorCode,
    Phase,
)
from agentweft.kernel.canonical import digest, to_json
from agentweft.kernel.errors import MisuseError, denied, not_found
from agentweft.kernel.services import Services
from agentweft.kernel.telemetry import Operation, current_trace_parent
from agentweft.kernel.tools import Caller
from agentweft.storage.actions import Proposal
from agentweft.storage.runs import Lease

# 未成功的终态对应的错误码与说明。
_FAILURES = {
    ActionState.FAILED: (ErrorCode.UPSTREAM_REJECTED, "下游拒绝了写入"),
    ActionState.REJECTED: (ErrorCode.FORBIDDEN, "审批人拒绝了写入"),
    ActionState.EXPIRED: (ErrorCode.DEADLINE_EXCEEDED, "审批超时"),
    ActionState.CANCELLED: (ErrorCode.CANCELLED, "写入已取消"),
}


async def propose(
    services: Services,
    caller: Caller,
    action: Action[Any, Any],
    data: BaseModel,
    lease: Lease | None,
) -> ActionTicket:
    """检查声明、停用、权限与预算后登记写入意图。

    Args:
        services: 内核对象。
        caller: 发起方。
        action: 写动作声明。
        data: 已校验的参数。
        lease: 所属任务的执行权；由工具网关发起时为 None。

    Returns:
        提案凭证。

    Raises:
        AgentWeftError: 被拒绝，或同一业务键已有不同参数的有效动作。
    """
    with services.telemetry.span(Operation.PROPOSE, action.name) as span:
        if action not in caller.instance.application.actions:
            raise denied(f"应用没有声明写动作 {action.name}")
        principal = caller.principal
        services.directory.require_enabled(principal.tenant_id, "operation", action.name)
        await services.access.require(principal, action.permission)
        caller.meter.count_call()
        params = to_json(data)
        ticket = await services.actions.propose(
            Proposal(
                lease=lease,
                principal=principal,
                instance_id=caller.instance.instance_id,
                operation=action.name,
                environment=caller.instance.actions[action.name].environment,
                business_key=_business_key(action, data),
                params=params,
                digest=digest(params),
                resource_version=action.resource_version(data) if action.resource_version else None,
                approval=_approval(caller.instance.approvals[action.name]),
                trace_parent=current_trace_parent(),
            )
        )
        span.set_attribute("agentweft.action_id", str(ticket.action_id))
        return ticket


def _business_key(action: Action[Any, Any], data: BaseModel) -> str:
    """计算业务键，并拒绝不能用来去重的键。

    Args:
        action: 写动作声明。
        data: 已校验的参数。

    Returns:
        业务键。

    Raises:
        MisuseError: 键为空，或两次计算的结果不同。
    """
    key = action.business_key(data)
    if not key:
        raise MisuseError(f"写动作 {action.name} 的 business_key 为空，不同的写入会被当成同一次")
    if key != action.business_key(data):
        raise MisuseError(
            f"写动作 {action.name} 的 business_key 每次结果不同，重试会变成重复写入。"
            "它不能包含时间或随机数"
        )
    return key


async def read_receipt[Receipt: BaseModel](
    services: Services, caller: Caller, action: Action[Any, Receipt], ticket: ActionTicket
) -> Receipt:
    """读取已成功动作的回执。

    Args:
        services: 内核对象。
        caller: 发起方。
        action: 提案时使用的写动作。
        ticket: 提案凭证。

    Returns:
        下游回执。

    Raises:
        AgentWeftError: 动作不存在、不是由当前用户提出、尚未成功或已经失败。
    """
    principal = caller.principal
    record = await services.actions.get(principal.tenant_id, ticket.action_id)
    if (
        record is None
        or record.operation != action.name
        or principal.subject_id not in record.proposers
    ):
        raise not_found("写动作")
    if record.state is ActionState.SUCCEEDED:
        return action.receipt.model_validate(record.receipt)
    code, message = _FAILURES.get(record.state, (ErrorCode.CONFLICT, "写动作尚未完成"))
    raise AgentWeftError(code, message, phase=Phase.RESULT)


def _approval(policy: ApprovalPolicy) -> dict[str, JsonValue] | None:
    """转换成登记所需的审批要求。

    Args:
        policy: 最终审批要求。

    Returns:
        审批角色、时限与是否允许自批；免审批时为 None。
    """
    if policy.mode is ApprovalMode.NONE:
        return None
    return {"role": policy.role, "ttl_s": policy.ttl_s, "allow_self": policy.allow_self}
