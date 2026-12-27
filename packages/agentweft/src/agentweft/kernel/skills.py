"""加载个人 Skill 并固定版本。Skill 只影响表达与步骤，不能增加权限。"""

from collections.abc import MutableMapping

from agentweft.contracts import AgentWeftError, ErrorCode, Phase, SkillSnapshot
from agentweft.kernel.canonical import digest
from agentweft.kernel.services import Services
from agentweft.kernel.tools import Caller


async def load_skill(
    services: Services, caller: Caller, ref: str, pinned: MutableMapping[str, int]
) -> tuple[SkillSnapshot, bool]:
    """读取 Skill。同一次运行中始终返回首次加载的版本。

    Args:
        services: 内核对象。
        caller: 调用方，只能读取自己的 Skill。
        ref: 名称，或形如 `名称@版本` 的引用。
        pinned: 已固定的版本，首次加载时写入。

    Returns:
        不可变快照，以及是否首次加载。

    Raises:
        AgentWeftError: 不存在、未启用、已停用或内容与摘要不一致。
    """
    name, _, revision = ref.partition("@")
    services.directory.require_enabled(caller.principal.tenant_id, "skill", name)
    wanted = pinned.get(name) or (int(revision) if revision.isdecimal() else None)
    snapshot = await services.skills.load(
        caller.principal, caller.instance.instance_id, name, wanted
    )
    if snapshot is None:
        raise AgentWeftError(
            ErrorCode.NOT_FOUND, f"Skill {name} 不存在或未启用", phase=Phase.ADMISSION
        )
    if digest(snapshot.document) != snapshot.digest:
        raise AgentWeftError(
            ErrorCode.CONFLICT, f"Skill {name} 内容与摘要不一致", phase=Phase.RESULT
        )
    is_new = name not in pinned
    pinned[name] = int(snapshot.ref.rpartition("@")[2])
    return snapshot, is_new
