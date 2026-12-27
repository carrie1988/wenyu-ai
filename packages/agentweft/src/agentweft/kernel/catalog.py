"""进程内的能力目录：应用、工具实现、写动作连接器与模型客户端。"""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Any

from pydantic import BaseModel, JsonValue

from agentweft.contracts import (
    Action,
    ActionConnector,
    Application,
    Mode,
    ModelClient,
    OutputPolicy,
    Tool,
    ToolHandler,
)
from agentweft.kernel.canonical import digest
from agentweft.kernel.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class ModelSource:
    """一个已注册的模型服务。

    Attributes:
        ref: 引用名。并发上限按服务计算，与使用其中哪个模型无关。
        client: 客户端。
        max_concurrency: 全部进程合计的并发上限；None 表示由模型网关自行保护。
    """

    ref: str
    client: ModelClient
    max_concurrency: int | None


@dataclass(frozen=True, slots=True)
class BoundConnector:
    """写动作与它在某个环境中的连接器。

    Attributes:
        action: 写动作声明。
        connector: 连接器。
    """

    action: Action[Any, Any]
    connector: ActionConnector[Any, Any]


class Catalog:
    """启动时一次性注册全部能力，之后只读。

    Attributes:
        version: 发布版本号，与应用名共同组成发布版本编号。
        applications: 按名称索引的应用。
        handlers: 工具名到“实现引用名 → 实现”的映射。
        connectors: 按写动作名称与环境索引的连接器。
        models: 按引用名索引的模型服务。
    """

    def __init__(self, version: str) -> None:
        """创建空目录。

        Args:
            version: 发布版本号。代码、提示词或流程有变化时必须更换。
        """
        self.version = version
        self.applications: dict[str, Application[Any, Any]] = {}
        self.handlers: dict[str, dict[str, ToolHandler[Any, Any]]] = {}
        self.connectors: dict[tuple[str, str], BoundConnector] = {}
        self.models: dict[str, ModelSource] = {}
        self._tools: dict[str, Tool[Any, Any]] = {}

    def add(self, application: Application[Any, Any]) -> None:
        """注册应用，并检查声明是否自洽。

        Args:
            application: 应用声明。

        Raises:
            ConfigurationError: 名称重复或声明有问题。
        """
        problems = list(_declaration_problems(application))
        if application.name in self.applications:
            problems.append(f"应用 {application.name}: 重复注册")
        if problems:
            raise ConfigurationError(problems)
        self.applications[application.name] = application

    def tool[In: BaseModel, Out: BaseModel](
        self, tool: Tool[In, Out], handler: ToolHandler[In, Out], *, ref: str = "default"
    ) -> None:
        """注册工具实现。同一工具可以有多个实现，由应用实例选择。

        Args:
            tool: 工具声明。
            handler: 实现。
            ref: 实现的引用名，写在应用实例配置中。

        Raises:
            ConfigurationError: 引用名重复，或同名工具的声明不同。
        """
        if self._tools.setdefault(tool.name, tool) is not tool:
            raise ConfigurationError([f"工具 {tool.name}: 同名但声明不同"])
        refs = self.handlers.setdefault(tool.name, {})
        if ref in refs:
            raise ConfigurationError([f"工具 {tool.name}: 引用名 {ref} 重复"])
        refs[ref] = handler

    def connector[In: BaseModel, Receipt: BaseModel](
        self,
        action: Action[In, Receipt],
        connector: ActionConnector[In, Receipt],
        *,
        environment: str,
    ) -> None:
        """注册写动作连接器，只在动作执行器进程中使用。

        Args:
            action: 写动作声明。
            connector: 连接器。
            environment: `simulator`、`staging` 或 `production`。

        Raises:
            ConfigurationError: 同一环境重复注册。
        """
        key = (action.name, environment)
        if key in self.connectors:
            raise ConfigurationError([f"写动作 {action.name}: 环境 {environment} 重复注册"])
        self.connectors[key] = BoundConnector(action, connector)

    def model(self, ref: str, client: ModelClient, *, max_concurrency: int | None = None) -> None:
        """注册模型服务。

        Args:
            ref: 引用名，写在应用实例配置中。
            client: 客户端。
            max_concurrency: 全部进程合计的并发上限。

        Raises:
            ConfigurationError: 引用名重复。
        """
        if ref in self.models:
            raise ConfigurationError([f"模型服务 {ref}: 重复注册"])
        self.models[ref] = ModelSource(ref, client, max_concurrency)

    def release_id(self, application: str) -> str:
        """得出应用在本版本中的发布版本编号。

        Args:
            application: 应用名称。

        Returns:
            形如 `名称@版本号` 的编号。
        """
        return f"{application}@{self.version}"

    def manifest(self, application: str) -> dict[str, JsonValue]:
        """生成版本内容说明，用于核对同一编号没有对应不同内容。

        Args:
            application: 应用名称。

        Returns:
            应用、工具、动作与模型角色的声明摘要。
        """
        app = self.applications[application]
        return {
            "version": self.version,
            "mode": app.mode.value,
            "input": digest(app.input.model_json_schema()),
            "output": digest(app.output.model_json_schema()),
            "tools": {
                tool.name: digest([tool.input.model_json_schema(), tool.output.model_json_schema()])
                for tool in app.tools
            },
            "actions": {
                action.name: digest(
                    [action.input.model_json_schema(), action.receipt.model_json_schema()]
                )
                for action in app.actions
            },
            "models": [role.name for role in app.models],
        }


def _declaration_problems(app: Application[Any, Any]) -> Iterator[str]:
    """检查应用声明。

    Args:
        app: 应用声明。

    Yields:
        每个问题一行说明。
    """
    where = f"应用 {app.name}"
    names = Counter(item.name for group in (app.tools, app.actions, app.models) for item in group)
    yield from (f"{where}: {name} 重复声明" for name, count in names.items() if count > 1)
    if app.mode is Mode.INLINE and app.actions:
        yield f"{where}: 短请求不能声明写动作，请改为启动长任务"
    if app.mode is Mode.DURABLE and app.session is not None:
        yield f"{where}: 长任务不能声明会话"
    if app.models and app.budget.model_tokens <= 0:
        yield f"{where}: 使用模型时必须设置令牌预算"
    problems = chain.from_iterable(map(_tool_problems, app.tools))
    yield from (f"{where}: {problem}" for problem in problems)


def _tool_problems(tool: Tool[Any, Any]) -> Iterator[str]:
    """检查工具的输出模型与输出策略是否一致。

    Args:
        tool: 工具声明。

    Yields:
        每个问题一行说明。
    """
    allows_extra = tool.output.model_config.get("extra") == "allow"
    if tool.output_policy is OutputPolicy.PASSTHROUGH and not allows_extra:
        yield f"透传工具 {tool.name} 的输出模型必须允许额外字段"
    if tool.output_policy is OutputPolicy.PROJECT and allows_extra:
        yield f"工具 {tool.name} 的输出模型允许额外字段，会把未声明的内容返回"
