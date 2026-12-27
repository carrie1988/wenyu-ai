"""受理长任务。HTTP 接口与业务代码启动任务都经过这里。"""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, JsonValue, ValidationError

from agentweft.contracts import (
    AgentWeftError,
    Application,
    ErrorCode,
    Mode,
    Phase,
    Principal,
    RunTicket,
)
from agentweft.kernel.access import Access
from agentweft.kernel.canonical import digest, to_json
from agentweft.kernel.instances import Directory
from agentweft.kernel.telemetry import current_trace_parent
from agentweft.storage.runs import NewRun, RunStore


class Admission:
    """核对实例、权限与输入后登记任务。

    Attributes:
        directory: 应用实例。
        access: 权限检查。
        runs: 任务存取。
    """

    def __init__(self, directory: Directory, access: Access, runs: RunStore) -> None:
        """绑定依赖。

        Args:
            directory: 应用实例。
            access: 权限检查。
            runs: 任务存取。
        """
        self.directory = directory
        self.access = access
        self.runs = runs

    async def accept(
        self,
        principal: Principal,
        instance_id: str,
        payload: JsonValue | BaseModel,
        request_key: str,
        parent_run_id: UUID | None = None,
    ) -> RunTicket:
        """受理一个长任务。相同请求键返回原任务。

        Args:
            principal: 发起人。
            instance_id: 应用实例编号。
            payload: 任务输入，按应用的输入模型校验。
            request_key: 请求键。
            parent_run_id: 启动它的任务；没有为 None。

        Returns:
            任务凭证。

        Raises:
            AgentWeftError: 无权限、输入无效、排队已满，或请求键已用于不同内容。
        """
        application = self.directory.find(principal.tenant_id, instance_id).application
        require_mode(application, Mode.DURABLE)
        await self.access.require(principal, application.permission)
        content = to_json(parse_input(application, payload))
        return await self.runs.accept(
            NewRun(
                instance_id=instance_id,
                principal=principal,
                request_key=request_key,
                payload=content,
                digest=digest(content),
                parent_run_id=parent_run_id,
                trace_parent=current_trace_parent(),
            )
        )


def require_mode(application: Application[Any, Any], mode: Mode) -> None:
    """确认应用的执行方式与调用方式一致。

    Args:
        application: 应用声明。
        mode: 调用方式。

    Raises:
        AgentWeftError: 不一致。
    """
    if application.mode is not mode:
        raise AgentWeftError(
            ErrorCode.UNSUPPORTED,
            f"应用的执行方式是 {application.mode.value}，不支持以 {mode.value} 调用",
            phase=Phase.ADMISSION,
        )


def parse_input(application: Application[Any, Any], payload: JsonValue | BaseModel) -> BaseModel:
    """按应用的输入模型校验输入。

    Args:
        application: 应用声明。
        payload: 输入。

    Returns:
        已校验的输入。
    """
    return parse_model(application.input, payload)


def parse_model(model: type[BaseModel], payload: JsonValue | BaseModel) -> BaseModel:
    """按指定模型校验来自外部的内容。

    Args:
        model: 应用、工具或写动作的输入模型。
        payload: 内容。

    Returns:
        已校验的模型实例。

    Raises:
        AgentWeftError: 内容无效，说明中只包含字段名与原因。
    """
    try:
        return payload if isinstance(payload, model) else model.model_validate(payload)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, item['loc']))} {item['msg']}" for item in error.errors()
        )
        raise AgentWeftError(
            ErrorCode.INVALID_INPUT, f"输入不符合契约: {problems}", phase=Phase.ADMISSION
        ) from None
