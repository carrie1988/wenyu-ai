"""短请求：在接收请求的进程内执行，不写任务记录。"""

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from pydantic import BaseModel, JsonValue

from agentweft.contracts import Mode, Principal
from agentweft.kernel.admission import parse_input, require_mode
from agentweft.kernel.conversation import Conversation
from agentweft.kernel.execution import execute
from agentweft.kernel.limits import Meter
from agentweft.kernel.logcontext import bind_log_context
from agentweft.kernel.publishing import Forwarder, Publisher, discard
from agentweft.kernel.scope import RunScope
from agentweft.kernel.services import Services
from agentweft.kernel.telemetry import Operation
from agentweft.kernel.tools import Caller


@dataclass(frozen=True, slots=True)
class Reply:
    """短请求的结果。

    Attributes:
        output: 业务结果。
        usage: 调用次数、令牌与耗时，格式与长任务的用量相同。
    """

    output: BaseModel
    usage: Mapping[str, float]


async def invoke(
    services: Services,
    principal: Principal,
    instance_id: str,
    payload: JsonValue | BaseModel,
    *,
    session_id: UUID | None = None,
    publisher: Publisher | None = None,
) -> Reply:
    """执行一个短请求。取消调用它的任务即可中止执行。

    Args:
        services: 内核对象。
        principal: 发起人。
        instance_id: 应用实例编号。
        payload: 输入，按应用的输入模型校验。
        session_id: 会话编号；应用没有会话时为 None。
        publisher: 事件去向；None 表示不需要流式输出。

    Returns:
        业务结果与用量。

    Raises:
        AgentWeftError: 被拒绝或执行失败。
    """
    instance = services.directory.find(principal.tenant_id, instance_id)
    application = instance.application
    attributes = {"agentweft.instance": instance_id, "agentweft.tenant": principal.tenant_id}
    if session_id:
        attributes["session.id"] = str(session_id)
    with (
        bind_log_context(tenant_id=principal.tenant_id, instance_id=instance_id),
        services.telemetry.span(Operation.INVOKE, application.name, attributes),
    ):
        require_mode(application, Mode.INLINE)
        await services.access.require(principal, application.permission)
        caller = Caller(principal, instance, Meter(application.budget))
        scope = RunScope(
            services=services,
            caller=caller,
            publisher=publisher or Forwarder(discard),
            conversation=Conversation(services.sessions, caller, session_id),
        )
        output = await execute(scope, parse_input(application, payload))
        return Reply(output, caller.meter.export())
