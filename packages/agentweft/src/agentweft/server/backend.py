"""接口处理函数共用的依赖：内核对象、当前主体与可见性检查。"""

import threading
from collections.abc import Set
from dataclasses import dataclass, field
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, Request

from agentweft.contracts import Principal
from agentweft.kernel.errors import not_found
from agentweft.kernel.instances import ResolvedInstance
from agentweft.kernel.services import Platform, Services
from agentweft.storage.actions import ActionRecord, ApprovalStore
from agentweft.storage.database import Database
from agentweft.storage.runs import RunView

# 运维权限：查看本租户的全部任务与动作，处理转人工的动作。
OPERATE = "agentweft.operate"


@dataclass(frozen=True, slots=True)
class Backend:
    """接口进程的全部依赖，保存在应用状态中。

    Attributes:
        platform: 平台装配。
        services: 内核对象。
        approvals: 审批查询与决定。
        database: 使用接口角色的数据库。
        stopping: 进程正在停止。由信号处理函数设置，因此不能使用 `asyncio.Event`。
    """

    platform: Platform
    services: Services
    approvals: ApprovalStore
    database: Database
    stopping: threading.Event = field(default_factory=threading.Event)

    async def usable_instance(self, principal: Principal, instance_id: str) -> ResolvedInstance:
        """取得当前主体可以使用的应用实例。

        Args:
            principal: 当前主体。
            instance_id: 应用实例编号。

        Returns:
            应用实例。

        Raises:
            AgentWeftError: 不存在、已停用或没有应用权限。
        """
        instance = self.services.directory.find(principal.tenant_id, instance_id)
        await self.services.access.require(principal, instance.application.permission)
        return instance

    async def visible_run(self, principal: Principal, run_id: UUID) -> RunView:
        """读取当前主体可以查看的任务。

        Args:
            principal: 当前主体。
            run_id: 任务编号。

        Returns:
            任务视图。

        Raises:
            AgentWeftError: 不存在或无权查看，两者不作区分。
        """
        view = await self.services.views.get(principal.tenant_id, run_id)
        if view is None or not await self._may_see(principal, {view.subject_id}):
            raise not_found("任务")
        return view

    async def visible_action(self, principal: Principal, action_id: UUID) -> ActionRecord:
        """读取当前主体可以查看的写动作。

        Args:
            principal: 当前主体。
            action_id: 动作编号。

        Returns:
            动作内容。

        Raises:
            AgentWeftError: 不存在或无权查看，两者不作区分。
        """
        record = await self.services.actions.get(principal.tenant_id, action_id)
        if record is None or not await self._may_see(principal, record.proposers):
            raise not_found("写动作")
        return record

    async def _may_see(self, principal: Principal, owners: Set[str]) -> bool:
        """判断能否查看一项内容。

        Args:
            principal: 当前主体。
            owners: 内容所有者。

        Returns:
            本人或运维人员为 True。
        """
        if principal.subject_id in owners:
            return True
        return OPERATE in await self.services.access.permissions(principal)


def _backend(request: Request) -> Any:
    """取得应用状态中的依赖。

    Args:
        request: 当前请求。

    Returns:
        接口依赖。
    """
    return request.app.state.backend


async def _principal(request: Request) -> Principal:
    """识别当前主体。

    Args:
        request: 当前请求。

    Returns:
        可信主体。
    """
    backend: Backend = request.app.state.backend
    return await backend.platform.identity.authenticate(request.headers)


# 服务对象，在处理函数参数中声明，由 FastAPI 注入。
CurrentBackend = Annotated[Backend, Depends(_backend)]
# 当前主体，由 FastAPI 注入。
CurrentUser = Annotated[Principal, Depends(_principal)]
