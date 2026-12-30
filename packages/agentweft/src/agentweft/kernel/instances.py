"""应用实例：把应用声明与某个租户的模型、工具实现、目标环境和参数绑定起来。"""

import dataclasses
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from agentweft.contracts import Action, Application, ApprovalMode, ApprovalPolicy, ToolHandler
from agentweft.kernel.catalog import Catalog, ModelSource
from agentweft.kernel.errors import ConfigurationError, disabled, not_found
from agentweft.storage.control import ControlStore


# 一个模型角色的绑定。
class ModelBinding(BaseModel):
    # 拒绝未知字段，避免拼写错误被忽略。
    model_config = ConfigDict(extra="forbid")
    # 模型服务的引用名。
    client: str
    # 模型名，原样传给模型服务。
    model: str
    # 等待模型响应的时限，单位秒：一次返回时等待整个回复，逐段返回时等待下一段。
    # 实际时限不超过任务剩余时间。
    timeout_s: float = 120.0
    # 附加参数，例如供应方特有的开关。
    options: dict[str, JsonValue] = Field(default_factory=dict)


# 对写动作默认审批要求的收紧。
class ApprovalOverride(BaseModel):
    # 拒绝未知字段。
    model_config = ConfigDict(extra="forbid")
    # 审批角色，等同于一项平台权限。
    role: str
    # 等待审批的最长时间，单位秒。
    ttl_s: int = 3600


# 一个写动作的绑定。
class ActionBinding(BaseModel):
    # 拒绝未知字段。
    model_config = ConfigDict(extra="forbid")
    # 目标环境，必须明确填写，没有默认值。
    environment: str
    # 收紧后的审批要求；None 表示使用声明中的默认值。
    approval: ApprovalOverride | None = None


# 应用实例的绑定配置，存于 `app_instances.config`。只含引用，不含凭据。
class InstanceConfig(BaseModel):
    # 拒绝未知字段。
    model_config = ConfigDict(extra="forbid")
    # 工具名到实现引用名；只有一个实现时可以省略。
    tools: dict[str, str] = Field(default_factory=dict)
    # 模型角色到绑定。
    models: dict[str, ModelBinding] = Field(default_factory=dict)
    # 写动作名到绑定。
    actions: dict[str, ActionBinding] = Field(default_factory=dict)
    # 可启动的长任务应用名到目标实例编号。
    starts: dict[str, str] = Field(default_factory=dict)
    # 传给应用的参数，按应用声明的参数模型校验。
    settings: dict[str, JsonValue] = Field(default_factory=dict)
    # 输入输出、提示词与工具结果的正文写入链路时，每项最多保留多少个字符；0 表示不记录。
    # 开启前，接收链路的平台必须获准保存这些内容。
    record_content_chars: int = Field(default=0, ge=0)


@dataclass(frozen=True, slots=True, kw_only=True)
class ResolvedInstance:
    """已通过检查、可以直接执行的应用实例。

    Attributes:
        tenant_id: 租户编号。
        instance_id: 实例编号。
        application: 应用声明。
        tools: 工具名到实现。
        models: 模型角色到模型服务与绑定。
        actions: 写动作名到绑定。
        approvals: 写动作名到最终审批要求。
        starts: 可启动的长任务应用名到实例编号。
        settings: 已校验的参数；应用没有声明参数时为 None。
        record_content_chars: 正文写入链路时每项最多保留多少个字符；0 表示不记录。
    """

    tenant_id: str
    instance_id: str
    application: Application[Any, Any]
    tools: Mapping[str, ToolHandler[Any, Any]]
    models: Mapping[str, tuple[ModelSource, ModelBinding]]
    actions: Mapping[str, ActionBinding]
    approvals: Mapping[str, ApprovalPolicy]
    starts: Mapping[str, str]
    settings: BaseModel | None
    record_content_chars: int


def resolve(catalog: Catalog, row: Mapping[str, Any]) -> ResolvedInstance:
    """核对一个实例的全部绑定。

    Args:
        catalog: 能力目录。
        row: 实例登记内容。

    Returns:
        可执行的实例。

    Raises:
        ConfigurationError: 配置不完整，列出全部问题。
    """
    where = f"实例 {row['tenant_id']}/{row['instance_id']}"
    app = catalog.applications.get(row["app_id"])
    if app is None:
        known = _listed(catalog.applications)
        raise ConfigurationError([f"{where}: 应用 {row['app_id']} 未注册，已注册: {known}"])
    try:
        config = InstanceConfig.model_validate(row["config"])
        settings = _settings(where, app.settings, config.settings) if app.settings else None
    except ValidationError as error:
        details = [
            f"{where}: {'.'.join(map(str, item['loc']))} {item['msg']}" for item in error.errors()
        ]
        raise ConfigurationError(details) from error
    problems = [f"{where}: {text}" for text in _binding_problems(catalog, app, config)]
    if problems:
        raise ConfigurationError(problems)
    return ResolvedInstance(
        tenant_id=row["tenant_id"],
        instance_id=row["instance_id"],
        application=app,
        tools={tool.name: _handlers(catalog, tool.name, config)[0] for tool in app.tools},
        models={
            role.name: (
                catalog.models[config.models[role.name].client],
                config.models[role.name],
            )
            for role in app.models
        },
        actions=config.actions,
        approvals={
            action.name: tighten(action, config.actions[action.name].approval)
            for action in app.actions
        },
        starts=config.starts,
        settings=settings,
        record_content_chars=config.record_content_chars,
    )


def _handlers(catalog: Catalog, tool: str, config: InstanceConfig) -> list[ToolHandler[Any, Any]]:
    """找出一个工具在本实例中可用的实现。

    Args:
        catalog: 能力目录。
        tool: 工具名。
        config: 实例配置。

    Returns:
        指定了引用名时最多一个；未指定时返回全部实现。
    """
    refs = catalog.handlers.get(tool, {})
    chosen = config.tools.get(tool)
    if chosen is None:
        return list(refs.values())
    return [refs[chosen]] if chosen in refs else []


def _binding_problems(
    catalog: Catalog, app: Application[Any, Any], config: InstanceConfig
) -> Iterator[str]:
    """核对绑定是否与声明一一对应。

    Args:
        catalog: 能力目录。
        app: 应用声明。
        config: 实例配置。

    Yields:
        每个问题一行说明。
    """
    for tool in app.tools:
        match len(_handlers(catalog, tool.name, config)):
            case 0:
                known = _listed(catalog.handlers.get(tool.name, {}))
                chosen = config.tools.get(tool.name, "default")
                yield f"工具 {tool.name} 没有实现 {chosen}，已用 catalog.tool 注册: {known}"
            case count if count > 1:
                known = _listed(catalog.handlers[tool.name])
                yield f"工具 {tool.name} 有 {count} 个实现，需要在 tools 中指定其中一个: {known}"
    for role in app.models:
        binding = config.models.get(role.name)
        if binding is None:
            yield f"模型角色 {role.name} 没有绑定，请在 models.{role.name} 中填写 client 与 model"
        elif binding.client not in catalog.models:
            known = _listed(catalog.models)
            yield f"模型角色 {role.name} 绑定的模型服务 {binding.client} 未注册，已注册: {known}"
    for name in sorted(app.starts - config.starts.keys()):
        yield f"没有为长任务应用 {name} 指定目标实例"
    yield from _action_problems(catalog, app, config)
    yield from _unknown_names(app, config)


def _action_problems(
    catalog: Catalog, app: Application[Any, Any], config: InstanceConfig
) -> Iterator[str]:
    """核对写动作的目标环境与审批要求。

    Args:
        catalog: 能力目录。
        app: 应用声明。
        config: 实例配置。

    Yields:
        每个问题一行说明。
    """
    for action in app.actions:
        bound = config.actions.get(action.name)
        if bound is None:
            yield f'写动作 {action.name} 没有绑定，请在 actions."{action.name}" 中填写 environment'
        elif (action.name, bound.environment) not in catalog.connectors:
            known = _listed(place for name, place in catalog.connectors if name == action.name)
            yield (
                f"写动作 {action.name} 在环境 {bound.environment} 没有连接器，"
                f"已用 catalog.connector 注册: {known}"
            )
        elif not _is_tightened(action, bound.approval):
            yield f"写动作 {action.name} 的审批配置放宽了声明中的要求"


def _unknown_names(app: Application[Any, Any], config: InstanceConfig) -> Iterator[str]:
    """找出配置了但应用没有声明的名称，通常是拼写错误。

    Args:
        app: 应用声明。
        config: 实例配置。

    Yields:
        每个问题一行说明。
    """
    groups: tuple[tuple[str, Iterable[str], set[str]], ...] = (
        ("tools", config.tools, {tool.name for tool in app.tools}),
        ("models", config.models, {role.name for role in app.models}),
        ("actions", config.actions, {action.name for action in app.actions}),
        ("starts", config.starts, set(app.starts)),
    )
    for group, configured, declared in groups:
        for name in sorted(set(configured) - declared):
            yield f"{group} 中的 {name} 未在应用中声明"
    if config.settings and app.settings is None:
        yield "应用没有声明参数，但配置了 settings"


def _settings(where: str, model: type[BaseModel], values: Mapping[str, JsonValue]) -> BaseModel:
    """校验应用参数。没有声明的名称默认报错，否则写错名称会悄悄使用默认值。

    Args:
        where: 实例位置，用于说明。
        model: 应用声明的参数模型。
        values: 实例配置中的参数。

    Returns:
        已校验的参数。

    Raises:
        ValidationError: 参数不符合声明。
        ConfigurationError: 应用的校验代码出错。
    """
    try:
        return model.model_validate(values, extra=model.model_config.get("extra") or "forbid")
    except ValidationError:
        raise
    except Exception as error:
        problem = f"{where}: 校验 settings 的代码出错: {type(error).__name__}: {error}"
        raise ConfigurationError([problem]) from error


def _listed(names: Iterable[str]) -> str:
    """列出可用的名称，便于发现拼写错误。

    Args:
        names: 名称。

    Returns:
        按字母排列的名称；没有时为“无”。
    """
    return "、".join(sorted(names)) or "无"


def _is_tightened(action: Action[Any, Any], override: ApprovalOverride | None) -> bool:
    """判断审批配置是否没有放宽声明中的要求。

    Args:
        action: 写动作声明。
        override: 实例中的配置。

    Returns:
        没有放宽为 True。
    """
    default = action.approval
    if override is None or default.mode is ApprovalMode.NONE:
        return True
    return override.role == default.role and override.ttl_s <= default.ttl_s


def tighten(action: Action[Any, Any], override: ApprovalOverride | None) -> ApprovalPolicy:
    """合并声明与实例配置。

    Args:
        action: 写动作声明。
        override: 实例中的配置，已确认没有放宽。

    Returns:
        最终审批要求。
    """
    if override is None:
        return action.approval
    return dataclasses.replace(
        action.approval, mode=ApprovalMode.ROLE, role=override.role, ttl_s=override.ttl_s
    )


class Directory:
    """全部应用实例与停用开关的内存快照，周期刷新，短请求因此不需要访问数据库。

    Attributes:
        catalog: 能力目录。
        control: 配置来源。
        refresh_s: 刷新周期，也是停用在短请求中生效的最长时间，单位秒。
    """

    def __init__(self, catalog: Catalog, control: ControlStore, refresh_s: float = 5.0) -> None:
        """创建空快照，首次使用前必须调用 `refresh`。

        Args:
            catalog: 能力目录。
            control: 配置来源。
            refresh_s: 刷新周期，单位秒。
        """
        self.catalog = catalog
        self.control = control
        self.refresh_s = refresh_s
        self._instances: dict[tuple[str, str], ResolvedInstance] = {}
        self._known: set[tuple[str, str]] = set()
        self._switches: set[tuple[str, str, str]] = set()

    async def refresh(self) -> list[str]:
        """重新读取配置。有问题的实例保留上一次可用的内容，不影响其他实例。

        Returns:
            全部问题；没有问题时为空列表。
        """
        # 停用必须立即生效，不受后面读取与解析实例是否成功影响。
        self._switches = await self.control.switches()
        fresh: dict[tuple[str, str], ResolvedInstance] = {}
        known: set[tuple[str, str]] = set()
        problems: list[str] = []
        for row in await self.control.instances():
            key = (row["tenant_id"], row["instance_id"])
            known.add(key)
            if not row["enabled"] or row["app_id"] not in self.catalog.applications:
                continue
            try:
                fresh[key] = resolve(self.catalog, row)
            except ConfigurationError as error:
                problems += error.problems
                if key in self._instances:
                    fresh[key] = self._instances[key]
        self._instances, self._known = fresh, known
        return problems

    def find(self, tenant_id: str, instance_id: str) -> ResolvedInstance:
        """取得可执行的实例。

        Args:
            tenant_id: 租户编号。
            instance_id: 实例编号。

        Returns:
            已解析的实例。

        Raises:
            AgentWeftError: 不存在、已停用或配置有问题。
        """
        instance = self._instances.get((tenant_id, instance_id))
        if instance is None:
            known = (tenant_id, instance_id) in self._known
            raise disabled(f"应用实例 {instance_id} 已停用") if known else not_found("应用实例")
        return instance

    def require_enabled(self, tenant_id: str, kind: str, name: str) -> None:
        """确认一项能力没有被停用。

        Args:
            tenant_id: 租户编号。
            kind: `tool`、`operation`、`skill` 或 `model`。
            name: 能力名称。

        Raises:
            AgentWeftError: 已停用。
        """
        if (tenant_id, kind, name) in self._switches:
            raise disabled(f"{name} 已停用")
