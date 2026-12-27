"""权限判断。结果短时缓存，写动作提交前跳过缓存。"""

import asyncio
import time
from collections import OrderedDict

from agentweft.contracts import AccessPolicy, AgentWeftError, ErrorCode, Phase, Principal
from agentweft.kernel.errors import denied
from agentweft.kernel.telemetry import log_failure

# 缓存的主体数量上限，超过后淘汰最久未使用的。
_MAX_ENTRIES = 10_000
# 查询权限的时限，单位秒。超过按不可用处理，不放行。
_QUERY_S = 5.0


class Access:
    """平台权限检查。

    Attributes:
        policy: 公司权限系统的适配。
        ttl_s: 缓存时间，也是撤权在查询类操作中生效的最长时间，单位秒。
    """

    def __init__(self, policy: AccessPolicy, ttl_s: float = 30.0) -> None:
        """创建检查器。

        Args:
            policy: 公司权限系统的适配。
            ttl_s: 缓存时间，单位秒。
        """
        self.policy = policy
        self.ttl_s = ttl_s
        self._cache: OrderedDict[tuple[str, str, str], tuple[float, frozenset[str]]] = OrderedDict()

    async def permissions(self, principal: Principal, *, fresh: bool = False) -> frozenset[str]:
        """查询主体的权限。

        Args:
            principal: 主体。
            fresh: 是否跳过缓存。

        Returns:
            权限名集合。

        Raises:
            AgentWeftError: 权限系统不可用。此时一律不放行。
        """
        key = (principal.tenant_id, principal.subject_id, principal.auth_ref)
        cached = self._cache.get(key)
        if not fresh and cached and cached[0] > time.monotonic():
            self._cache.move_to_end(key)
            return cached[1]
        try:
            async with asyncio.timeout(_QUERY_S):
                granted = await self.policy.permissions(principal)
        except AgentWeftError:
            raise
        except Exception as error:
            log_failure("查询权限", error)
            raise AgentWeftError(
                ErrorCode.UPSTREAM_UNAVAILABLE,
                "权限系统暂时不可用",
                phase=Phase.ADMISSION,
                retryable=True,
            ) from error
        self._cache[key] = (time.monotonic() + self.ttl_s, granted)
        if len(self._cache) > _MAX_ENTRIES:
            self._cache.popitem(last=False)
        return granted

    async def require(self, principal: Principal, permission: str, *, fresh: bool = False) -> None:
        """确认主体拥有一项权限。

        Args:
            principal: 主体。
            permission: 权限名。
            fresh: 是否跳过缓存。

        Raises:
            AgentWeftError: 没有权限。
        """
        if permission not in await self.permissions(principal, fresh=fresh):
            raise denied(f"缺少权限 {permission}")
