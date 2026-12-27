"""按每次执行为 dcode 提供执行环境、模型控制与中间件，供 `adapters.dcode` 使用。

dcode 是为单人使用的本地程序设计的：命令直接在本机执行，模型由名称创建。它没有提供替换这两项的参数，
而传入远程沙箱会关闭解释器与自动审批。因此这里替换它用到的几个构造函数，改为取当前执行的设置。
当前没有设置时使用原来的函数，dcode 的行为不变。
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Any

from deepagents import HarnessProfile, register_harness_profile
from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.local_shell import LocalShellBackend
from deepagents.backends.protocol import BackendProtocol, SandboxBackendProtocol
from deepagents_code import agent as upstream_agent
from deepagents_code import config as upstream_config
from deepagents_code import offload as upstream_offload
from deepagents_code._paths import PATHS
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel

from agentweft.adapters.governed import Control, govern
from agentweft.adapters.rooted import RootedBackend
from agentweft.kernel.errors import MisuseError


@dataclass(frozen=True, slots=True)
class Workplace:
    """执行命令与读写文件的地方。记忆、Skill、评审与历史存档也在这里读写，不接触本机的其他文件。

    Attributes:
        backend: 执行环境，路径与 dcode 看到的一致。评审工具会在线程中同步调用它，因此同步与异步方法
            都要支持。
        artifacts: 保存较长的输出与历史存档的目录，执行环境可以读写；不同用户应使用不同的目录。
    """

    backend: SandboxBackendProtocol
    artifacts: Path


@dataclass(frozen=True, slots=True)
class Profile:
    """dcode 在本机保存内容的位置，由环境变量 `DEEPAGENTS_HOME` 决定。业务据此设置执行环境的权限。

    Attributes:
        root: 根目录，保存着登录凭据与全部用户的内容，应当隐藏。
        own: 一个用户的记忆、Skill 与子 Agent，应当可以读写。
        plugins: 已安装的插件，应当可以读取。
    """

    root: Path
    own: Path
    plugins: Path

    @classmethod
    def of(cls, assistant_id: str) -> Profile:
        """得到一个用户的位置，目录可能还不存在。

        Args:
            assistant_id: 与 `dcode_agent` 相同的名称。

        Returns:
            各个位置，都已解析符号链接。
        """
        profile = PATHS.profile
        places = (profile.root, profile.agent_dir(assistant_id), profile.plugins_dir)
        return cls(*(path.resolve() for path in places))


@dataclass(frozen=True, slots=True)
class Hosting:
    """一次执行为 dcode 提供的内容。

    Attributes:
        control: 对按名称创建的模型的控制。
        workplace: 执行环境；None 表示使用 dcode 自带的本机环境。
        middleware: 加在主 Agent 与每个子 Agent 上的中间件。
        cwd: 工作目录，展示给审批人。
    """

    control: Control
    workplace: Workplace | None
    middleware: tuple[AgentMiddleware[Any, Any, Any], ...]
    cwd: str


# 当前执行的设置。
_current: ContextVar[Hosting | None] = ContextVar("agentweft_dcode", default=None)
# 已经登记过中间件的模型供应方。重复登记会使中间件出现两次。
_controlled: set[str] = set()
# 登记期间持有的锁，任务可能在不同线程中装配。
_controlling = Lock()


@contextmanager
def hosted(hosting: Hosting) -> Iterator[None]:
    """在此期间创建与执行的 dcode Agent 使用给定的设置。

    Args:
        hosting: 设置。

    Yields:
        生效期间。
    """
    token = _current.set(hosting)
    try:
        yield
    finally:
        _current.reset(token)


def current_hosting() -> Hosting:
    """取得当前执行的设置。

    Returns:
        设置。

    Raises:
        MisuseError: 不在 `dcode_agent` 的范围内。
    """
    hosting = _current.get()
    if hosting is None:
        raise MisuseError("应在 `async with dcode_agent(...)` 的范围内对话，离开后控制不再生效")
    return hosting


def control_stacks(model: BaseChatModel) -> None:
    """使该供应方的模型所在的每个 Agent 都带上当前执行的中间件，并关闭 dcode 对该模型的重试。

    Deep Agents 按供应方为主 Agent 与各个子 Agent 附加中间件，只有这个公开接口能作用于全部子 Agent。
    重试由框架负责；两层都重试会成倍增加请求，还可能在输出一部分之后重新输出。

    Args:
        model: Agent 使用的模型。

    Raises:
        MisuseError: 模型没有供应方名称。
    """
    provider = model._get_ls_params().get("ls_provider")
    if not provider:
        raise MisuseError(f"模型 {type(model).__name__} 没有供应方名称")
    # 模型不接受未声明的字段，dcode 也是这样写入的。
    object.__setattr__(model, upstream_config.MODEL_RETRIES_ATTR, 0)
    with _controlling:
        if provider not in _controlled:
            register_harness_profile(provider, HarnessProfile(extra_middleware=_middleware))
            _controlled.add(provider)


def _middleware() -> Sequence[AgentMiddleware[Any, Any, Any]]:
    """取得当前执行的中间件。

    Returns:
        中间件；没有设置时为空。
    """
    hosting = _current.get()
    return hosting.middleware if hosting else ()


def _workplace() -> Workplace | None:
    """取得当前执行的执行环境。

    Returns:
        执行环境；使用 dcode 自带的环境时为 None。
    """
    hosting = _current.get()
    return hosting.workplace if hosting else None


def _shell_backend(**options: Any) -> BackendProtocol:
    """代替 `LocalShellBackend`。

    Args:
        options: 原构造函数的参数。

    Returns:
        执行命令与读写文件的环境。
    """
    workplace = _workplace()
    return workplace.backend if workplace else LocalShellBackend(**options)


def _file_backend(
    root_dir: str | Path | None = None, virtual_mode: bool = False, **options: Any
) -> BackendProtocol:
    """代替 `FilesystemBackend`。

    Args:
        root_dir: 根目录。
        virtual_mode: 是否把根目录当作 `/`，此时不能访问其他目录。
        options: 原构造函数的其他参数。

    Returns:
        读写文件的环境。
    """
    workplace = _workplace()
    if workplace is None:
        return FilesystemBackend(root_dir=root_dir, virtual_mode=virtual_mode, **options)
    if virtual_mode and root_dir is not None:
        return RootedBackend(workplace.backend, str(root_dir))
    return workplace.backend


def _artifacts_root() -> upstream_offload._ArtifactsStorage:
    """代替同名函数，给出保存较长输出的位置。

    Returns:
        保存位置。
    """
    workplace = _workplace()
    if workplace is None:
        return upstream_offload._artifacts_root()
    return upstream_offload._ArtifactsStorage(root=str(workplace.artifacts))


def _history_root() -> Path:
    """代替 `_offload_fallback_root`，给出保存历史存档的位置。

    Returns:
        目录。
    """
    workplace = _workplace()
    return workplace.artifacts if workplace else upstream_offload._offload_fallback_root()


def _create_model(*args: Any, **options: Any) -> upstream_config.ModelResult:
    """代替 `create_model`，使按名称创建的模型也受控制。

    Args:
        args: 模型名称。
        options: 原函数的其他参数。

    Returns:
        模型与它的信息。
    """
    result = _original_create_model(*args, **options)
    hosting = _current.get()
    if hosting is None:
        return result
    model = govern(result.model, hosting.control)
    control_stacks(model)
    return replace(result, model=model)


# dcode 原来的函数，由替换后的函数调用。
_original_create_model = upstream_config.create_model
# 要替换的名称、所在模块与替换后的函数。
_REPLACED: tuple[tuple[Any, str, Any], ...] = (
    (upstream_agent, "LocalShellBackend", _shell_backend),
    (upstream_agent, "FilesystemBackend", _file_backend),
    (upstream_agent, "_artifacts_root", _artifacts_root),
    (upstream_agent, "_offload_fallback_root", _history_root),
    (upstream_config, "create_model", _create_model),
)
for _module, _name, _replacement in _REPLACED:
    # 上游改名时在这里失败，而不是悄悄失去沙箱。
    getattr(_module, _name)
    setattr(_module, _name, _replacement)
