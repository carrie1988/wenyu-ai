"""会话、个人 Skill 与用户反馈的存取。"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from agentweft.contracts import Principal, SkillSnapshot
from agentweft.storage.database import Database


class SessionStore:
    """会话状态，按版本号更新。

    Attributes:
        database: 使用接口角色的数据库。
    """

    def __init__(self, database: Database) -> None:
        """绑定数据库。

        Args:
            database: 使用接口角色的数据库。
        """
        self.database = database

    async def load(
        self, principal: Principal, instance_id: str, session_id: UUID
    ) -> tuple[int, dict[str, Any]]:
        """读取会话。

        Args:
            principal: 会话所有者。
            instance_id: 应用实例编号。
            session_id: 会话编号。

        Returns:
            版本号与状态；会话不存在或属于他人时为 0 和空字典。
        """
        rows = await self.database.read(
            principal.tenant_id,
            "SELECT version, state FROM sessions WHERE tenant_id = %s AND instance_id = %s "
            "AND session_id = %s AND subject_id = %s",
            *(principal.tenant_id, instance_id, session_id, principal.subject_id),
        )
        return (rows[0]["version"], rows[0]["state"]) if rows else (0, {})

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
            expected: 读取时的版本，新会话为 0。
            state: 新状态。

        Returns:
            新版本号。
        """
        rows = await self.database.call(
            "SELECT agentweft.save_session(%s, %s, %s, %s, %s, %s) AS version",
            *(principal.tenant_id, instance_id, session_id, principal.subject_id),
            *(expected, Jsonb(state)),
        )
        return int(rows[0]["version"])


@dataclass(frozen=True, slots=True)
class SkillEntry:
    """一个 Skill 的管理信息。

    Attributes:
        name: 名称。
        generation: 代次，修改时必须带回，防止并发覆盖。
        active_revision: 启用的版本；未启用为 None。
    """

    name: str
    generation: int
    active_revision: int | None


class SkillStore:
    """个人 Skill。每次保存产生不可变版本。

    Attributes:
        database: 所在数据库。
    """

    def __init__(self, database: Database) -> None:
        """绑定数据库。

        Args:
            database: 所在数据库。
        """
        self.database = database

    async def entries(self, principal: Principal, instance_id: str) -> list[SkillEntry]:
        """列出自己的 Skill。

        Args:
            principal: 所有者。
            instance_id: 应用实例编号。

        Returns:
            按名称排序的列表。
        """
        rows = await self.database.read(
            principal.tenant_id,
            "SELECT name, generation, active_revision FROM skills WHERE tenant_id = %s "
            "AND instance_id = %s AND owner_id = %s ORDER BY name",
            *(principal.tenant_id, instance_id, principal.subject_id),
        )
        return [SkillEntry(**row) for row in rows]

    async def load(
        self, principal: Principal, instance_id: str, name: str, revision: int | None
    ) -> SkillSnapshot | None:
        """读取一个版本。

        Args:
            principal: 所有者。
            instance_id: 应用实例编号。
            name: 名称。
            revision: 指定版本；None 表示当前启用的版本。

        Returns:
            不可变快照；不存在或未启用时为 None。
        """
        rows = await self.database.read(
            principal.tenant_id,
            "SELECT r.revision, r.digest, r.document FROM skills s JOIN skill_revisions r "
            "USING (tenant_id, instance_id, owner_id, name) WHERE s.tenant_id = %s "
            "AND s.instance_id = %s AND s.owner_id = %s AND s.name = %s "
            "AND s.active_revision IS NOT NULL AND r.revision = coalesce(%s, s.active_revision)",
            *(principal.tenant_id, instance_id, principal.subject_id, name, revision),
        )
        if not rows:
            return None
        return SkillSnapshot(
            f"{name}@{rows[0]['revision']}", rows[0]["digest"], rows[0]["document"]
        )

    async def save(
        self,
        principal: Principal,
        instance_id: str,
        name: str,
        generation: int,
        document: str,
        digest: str,
    ) -> int:
        """保存一个新版本，不改变启用状态。

        Args:
            principal: 所有者。
            instance_id: 应用实例编号。
            name: 名称。
            generation: 读取时的代次，新建为 0。
            document: 正文。
            digest: 正文摘要。

        Returns:
            新版本号。
        """
        rows = await self.database.call(
            "SELECT agentweft.save_skill(%s, %s, %s, %s, %s, %s, %s) AS revision",
            *(principal.tenant_id, instance_id, principal.subject_id, name, generation),
            *(document, digest),
        )
        return int(rows[0]["revision"])

    async def activate(
        self,
        principal: Principal,
        instance_id: str,
        name: str,
        generation: int,
        revision: int | None,
    ) -> int:
        """启用、回滚或停用。

        Args:
            principal: 所有者。
            instance_id: 应用实例编号。
            name: 名称。
            generation: 读取时的代次。
            revision: 要启用的版本；None 表示停用。

        Returns:
            新的代次。
        """
        rows = await self.database.call(
            "SELECT agentweft.activate_skill(%s, %s, %s, %s, %s, %s) AS generation",
            *(principal.tenant_id, instance_id, principal.subject_id, name, generation),
            revision,
        )
        return int(rows[0]["generation"])


async def save_feedback(
    database: Database,
    principal: Principal,
    instance_id: str,
    *,
    trace_id: str,
    rating: int,
    reason: str,
) -> None:
    """保存用户对一次回答的反馈。重复提交时以最后一次为准。

    Args:
        database: 使用接口角色的数据库。
        principal: 反馈人。
        instance_id: 应用实例编号。
        trace_id: 该次回答的链路编号。
        rating: 1 为有用，-1 为无用。
        reason: 用户填写的原因，可以为空。
    """
    await database.call(
        "SELECT agentweft.save_feedback(%s, %s, %s, %s, %s, %s)",
        *(principal.tenant_id, instance_id, principal.subject_id, trace_id, rating, reason),
    )
