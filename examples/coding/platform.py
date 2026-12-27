"""编程 Agent 的平台装配。真实项目中，用户与权限由公司系统的适配代替。"""

from agentweft.contracts import ModelClient
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.services import Platform
from agentweft.testing.users import Users
from examples.coding.agent import UNDO, coding_application
from examples.coding.confinement import Confine

# 示例用户与权限。
USERS = {"alice": {"coding.use"}, "bob": {"coding.use"}, "ops": {"agentweft.operate"}}


def build_platform(
    primary: ModelClient, fallback: ModelClient, *, confine: Confine | None = None
) -> Platform:
    """装配平台。测试用它替换模型与沙箱。

    Args:
        primary: 主模型服务。
        fallback: 备用模型服务。
        confine: 系统沙箱；None 表示自动选择。

    Returns:
        平台装配结果。
    """
    catalog = Catalog("1.0.0")
    catalog.add(coding_application(confine))
    catalog.add(UNDO)
    catalog.model("primary", primary, max_concurrency=10)
    catalog.model("fallback", fallback, max_concurrency=10)
    users = Users(USERS)
    return Platform(catalog=catalog, identity=users, access=users)
