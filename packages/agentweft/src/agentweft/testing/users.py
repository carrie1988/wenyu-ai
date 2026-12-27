"""固定的用户与权限，同时充当身份系统和权限系统。只能用于开发与测试。"""

from collections.abc import Collection, Mapping

from agentweft.contracts import AgentWeftError, ErrorCode, Phase, Principal


class Users:
    """用户名就是登录凭据，不做任何校验。

    Attributes:
        grants: 用户名到权限的映射。测试可以随时修改，模拟撤权。
        tenant_id: 全部用户所属的租户。
    """

    def __init__(self, grants: Mapping[str, Collection[str]], tenant_id: str = "local") -> None:
        """定义用户。

        Args:
            grants: 用户名到权限的映射。
            tenant_id: 租户编号。
        """
        self.grants = {name: set(permissions) for name, permissions in grants.items()}
        self.tenant_id = tenant_id

    def principal(self, name: str) -> Principal:
        """取得一个用户的主体。

        Args:
            name: 用户名。

        Returns:
            主体。
        """
        return Principal(self.tenant_id, name, f"session-{name}")

    async def authenticate(self, headers: Mapping[str, str]) -> Principal:
        """把 `Authorization: Bearer 用户名` 识别为对应用户。

        Args:
            headers: 请求头。

        Returns:
            主体。

        Raises:
            AgentWeftError: 没有凭据，或用户不存在。
        """
        name = headers.get("authorization", "").removeprefix("Bearer ")
        if name not in self.grants:
            raise AgentWeftError(ErrorCode.UNAUTHENTICATED, "没有登录", phase=Phase.ADMISSION)
        return self.principal(name)

    async def permissions(self, principal: Principal) -> frozenset[str]:
        """查询当前权限。

        Args:
            principal: 主体。

        Returns:
            权限集合；用户已删除时为空。
        """
        return frozenset(self.grants.get(principal.subject_id, ()))
