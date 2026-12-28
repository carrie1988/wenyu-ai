"""一个进程内共用的全部内核对象。"""

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from agentweft.contracts import AccessPolicy, IdentityProvider
from agentweft.kernel.access import Access
from agentweft.kernel.admission import Admission
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.errors import ConfigurationError
from agentweft.kernel.feed import Feed
from agentweft.kernel.instances import Directory
from agentweft.kernel.limits import Gates
from agentweft.kernel.models import ModelCalls
from agentweft.kernel.telemetry import Telemetry
from agentweft.kernel.tools import ToolCalls
from agentweft.storage.actions import ActionStore
from agentweft.storage.control import ControlStore
from agentweft.storage.database import Database
from agentweft.storage.runs import RunStore, RunViews
from agentweft.storage.sessions import SessionStore, SkillStore
from agentweft.storage.signals import Signals

# 创建一个上下文管理器：进入时装载数据、建立连接，退出时释放。
type Resources = Callable[[], AbstractAsyncContextManager[Any]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Platform:
    """平台项目提供的装配结果，是框架启动所需的唯一输入。

    Attributes:
        catalog: 应用、工具实现、连接器与模型服务。
        identity: 公司身份系统的适配。
        access: 公司权限系统的适配。
        replicas: 会调用下游的进程总数上限，用来分配全局并发，必须与自动扩容上限一致。
        environment: 写动作的目标环境，执行器只处理这一环境的动作。
        secrets: 本进程持有的凭据值，只用于在日志中遮盖。
        resources: 业务代码需要提前准备的资源，例如内存索引与连接池。接口、Worker 与执行器在
            开始工作前各进入一次，失败时进程退出；`check` 与 `publish` 命令不会进入。
        routers: 附加的 FastAPI 路由，用于保留已有接口的路径与格式。与框架接口重名时不生效。
    """

    catalog: Catalog
    identity: IdentityProvider
    access: AccessPolicy
    replicas: int = 1
    environment: str = "simulator"
    secrets: tuple[str, ...] = field(default=(), repr=False)
    resources: Resources = nullcontext
    routers: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        """检查并发上限能分给每个进程。

        Raises:
            ConfigurationError: 某个上限小于进程数，会有进程完全不能调用下游。
        """
        limits = {
            f"工具 {tool.name}": tool.max_concurrency
            for application in self.catalog.applications.values()
            for tool in application.tools
        } | {f"模型服务 {ref}": model.max_concurrency for ref, model in self.catalog.models.items()}
        problems = [
            f"{name}: 并发上限 {limit} 小于进程数 {self.replicas}"
            for name, limit in limits.items()
            if limit is not None and limit < self.replicas
        ]
        if problems:
            raise ConfigurationError(problems)


@dataclass(frozen=True, slots=True, kw_only=True)
class Services:
    """各进程按自己的数据库账号创建一份。

    Attributes:
        catalog: 能力目录。
        directory: 应用实例与停用开关。
        access: 权限检查。
        telemetry: 观测入口。
        tools: 工具调用。
        models: 模型调用。
        admission: 长任务受理。
        feed: 任务事件续读。
        runs: 任务存取。
        views: 任务查询。
        actions: 写动作账本。
        sessions: 会话。
        skills: 个人 Skill。
        signals: 数据库通知。
        resources: 业务代码需要提前准备的资源。
        checkpoints: 流程检查点所在的数据库；不执行长任务的进程为 None。
    """

    catalog: Catalog
    directory: Directory
    access: Access
    telemetry: Telemetry
    tools: ToolCalls
    models: ModelCalls
    admission: Admission
    feed: Feed
    runs: RunStore
    views: RunViews
    actions: ActionStore
    sessions: SessionStore
    skills: SkillStore
    signals: Signals
    resources: Resources
    checkpoints: Database | None = None


def assemble(
    platform: Platform, database: Database, checkpoints: Database | None = None
) -> Services:
    """创建内核对象，不访问数据库。

    Args:
        platform: 平台装配。
        database: 使用本进程角色的数据库。
        checkpoints: 流程检查点所在的数据库，只有执行长任务的进程需要。

    Returns:
        内核对象。
    """
    directory = Directory(platform.catalog, ControlStore(database))
    access, gates, telemetry = Access(platform.access), Gates(platform.replicas), Telemetry()
    runs, views, signals = RunStore(database), RunViews(database), Signals(database.dsn)
    return Services(
        catalog=platform.catalog,
        directory=directory,
        access=access,
        telemetry=telemetry,
        tools=ToolCalls(directory, access, gates, telemetry),
        models=ModelCalls(directory, gates, telemetry),
        admission=Admission(directory, access, runs),
        feed=Feed(views, signals),
        runs=runs,
        views=views,
        actions=ActionStore(database),
        sessions=SessionStore(database),
        skills=SkillStore(database),
        signals=signals,
        resources=platform.resources,
        checkpoints=checkpoints,
    )
