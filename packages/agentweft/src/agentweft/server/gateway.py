"""工具网关：外部编排系统直接使用应用清单中的只读工具与写动作。"""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, JsonValue

from agentweft.contracts import Principal
from agentweft.kernel.admission import parse_model
from agentweft.kernel.canonical import to_json
from agentweft.kernel.errors import not_found
from agentweft.kernel.limits import Meter
from agentweft.kernel.proposals import propose
from agentweft.kernel.tools import Caller
from agentweft.server.backend import Backend, CurrentBackend, CurrentUser
from agentweft.server.protocol import InputBody

router = APIRouter(prefix="/v1/apps/{instance}", tags=["工具网关"])


# 工具网关提交写动作的请求体。
class ProposeBody(BaseModel):
    # 写动作名称。
    action: str
    # 参数，按写动作的参数模型校验。
    input: JsonValue


async def _gateway_caller(backend: Backend, user: Principal, instance: str) -> Caller:
    """为工具网关的一次调用创建调用方。每次调用单独计算预算。

    Args:
        backend: 接口依赖。
        user: 当前主体。
        instance: 应用实例编号。

    Returns:
        调用方。
    """
    resolved = await backend.usable_instance(user, instance)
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
