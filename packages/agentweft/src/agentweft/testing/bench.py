"""不需要数据库，直接执行短请求。除会话与实例配置保存在内存外，与线上使用同一套内核。"""

import copy
import dataclasses
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from agentweft.contracts import AgentWeftError, ErrorCode, EventKind, Phase, Principal
from agentweft.kernel.errors import ConfigurationError
from agentweft.kernel.inline import invoke
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.publishing import Forwarder, Payload
from agentweft.kernel.services import Platform, Services, assemble
from agentweft.storage.control import ControlStore
from agentweft.storage.database import Database
from agentweft.storage.sessions import SessionStore


class _FixedControl(ControlStore):
    """内存中的实例配置。

    Attributes:
        entries: 全部应用实例。
    """

    def __init__(self, database: Database, entries: Iterable[InstanceEntry]) -> None:
        """保存配置。

        Args:
            database: 不会被使用的数据库对象。
            entries: 全部应用实例。
        """
        super().__init__(database)
        self.entries = list(entries)

    async def instances(self) -> list[dict[str, Any]]:
        """列出全部应用实例。

        Returns:
            与数据库查询相同格式的行。
        """
        return [
            {
                "tenant_id": entry.tenant,
                "instance_id": entry.id,
                "app_id": entry.application,
                "enabled": entry.enabled,
                "config": entry.config,
            }
            for entry in self.entries
        ]

    async def switches(self) -> set[tuple[str, str, str]]:
        """列出停用项。

        Returns:
            空集合。
        """
        return set()


class _MemorySessions(SessionStore):
    """内存中的会话，并发规则与数据库一致。

    Attributes:
        states: 会话的版本与内容。
    """

    def __init__(self, database: Database) -> None:
        """创建空会话。

        Args:
            database: 不会被使用的数据库对象。
        """
        super().__init__(database)
        self.states: dict[tuple[str, str, str, UUID], tuple[int, dict[str, Any]]] = {}

    async def load(
        self, principal: Principal, instance_id: str, session_id: UUID
    ) -> tuple[int, dict[str, Any]]:
        """读取会话。

        Args:
            principal: 会话所有者。
            instance_id: 应用实例编号。
            session_id: 会话编号。

        Returns:
            版本号与状态；不存在时为 0 和空字典。
        """
        key = (principal.tenant_id, principal.subject_id, instance_id, session_id)
        return copy.deepcopy(self.states.get(key, (0, {})))

    async def save(
        self,
        principal: Principal,
        instance_id: str,
        session_id: UUID,
        expected: int,
        state: Mapping[str, Any],
    ) -> int:
        """保存会话。

        Args:
            principal: 会话所有者。
            instance_id: 应用实例编号。
            session_id: 会话编号。
            expected: 读取时的版本。
            state: 新状态。

        Returns:
            新版本号。

        Raises:
            AgentWeftError: 读取之后已被修改。
        """
        key = (principal.tenant_id, principal.subject_id, instance_id, session_id)
        if self.states.get(key, (0, {}))[0] != expected:
            raise AgentWeftError(ErrorCode.CONFLICT, "会话已被修改", phase=Phase.ADMISSION)
        self.states[key] = (expected + 1, copy.deepcopy(dict(state)))
        return expected + 1


@dataclass(frozen=True, slots=True)
class Outcome:
    """一次短请求的结果。

    Attributes:
        output: 业务结果。
        usage: 调用次数、令牌与耗时。
        events: 期间发送的进度、文字与产物。
    """

    output: BaseModel
    usage: Mapping[str, float]
    events: list[tuple[EventKind, Payload]]

    @property
    def text(self) -> str:
        """拼接后的回复文字。"""
        text = ""
        for kind, payload in self.events:
            if kind is EventKind.TEXT_REPLACE:
                text = str(payload["text"])
            elif kind is EventKind.TEXT_DELTA:
                text += str(payload["text"])
        return text


class Bench:
    """短请求测试台。长任务、写动作与个人 Skill 需要数据库，请使用 `Stack`。

    Attributes:
        services: 内核对象。
    """

    def __init__(self, services: Services) -> None:
        """绑定内核对象。请使用 `create`。

        Args:
            services: 内核对象。
        """
        self.services = services

    @classmethod
    async def create(cls, platform: Platform, entries: Iterable[InstanceEntry]) -> "Bench":
        """创建测试台并核对实例配置。

        Args:
            platform: 平台装配。
            entries: 应用实例，通常来自 `load_instances`。

        Returns:
            测试台。

        Raises:
            ConfigurationError: 实例配置有问题。
        """
        # 连接池从不打开，误用数据库会立即报错。
        database = Database("")
        services = dataclasses.replace(
            assemble(platform, database), sessions=_MemorySessions(database)
        )
        services.directory.control = _FixedControl(database, entries)
        if problems := await services.directory.refresh():
            raise ConfigurationError(problems)
        return cls(services)

    async def invoke(
        self,
        instance_id: str,
        payload: Mapping[str, Any] | BaseModel,
        principal: Principal,
        *,
        session_id: UUID | None = None,
    ) -> Outcome:
        """执行一个短请求。

        Args:
            instance_id: 应用实例编号。
            payload: 输入。
            principal: 发起人。
            session_id: 会话编号。

        Returns:
            业务结果、用量与期间的事件。
        """
        events: list[tuple[EventKind, Payload]] = []

        async def collect(kind: EventKind, content: Payload) -> None:
            """保存一个事件。"""
            events.append((kind, content))

        reply = await invoke(
            self.services,
            principal,
            instance_id,
            payload if isinstance(payload, BaseModel) else dict(payload),
            session_id=session_id,
            publisher=Forwarder(collect),
        )
        return Outcome(reply.output, reply.usage, events)
