"""发布：核对实例文件，登记发布版本、连接器与应用实例。"""

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentweft.kernel.canonical import digest
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.errors import ConfigurationError
from agentweft.kernel.instances import resolve
from agentweft.storage.control import ControlStore, InstanceRow


# 实例文件中的一个应用实例。
class InstanceEntry(BaseModel):
    # 拒绝未知字段，避免拼写错误被忽略。
    model_config = ConfigDict(extra="forbid")
    # 租户编号。
    tenant: str
    # 实例编号，出现在接口路径中。
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    # 应用名称。
    application: str
    # 同时运行的长任务上限。
    max_running: int = Field(default=20, gt=0)
    # 排队上限。
    max_queued: int = Field(default=1000, gt=0)
    # 是否启用。
    enabled: bool = True
    # 绑定配置，格式见 `InstanceConfig`。
    config: dict[str, Any] = Field(default_factory=dict)


# 实例文件，TOML 格式。
class InstanceFile(BaseModel):
    # 拒绝未知字段。
    model_config = ConfigDict(extra="forbid")
    # 全部应用实例。
    instances: list[InstanceEntry]


def load_instances(catalog: Catalog, path: Path) -> list[InstanceEntry]:
    """读取实例文件并核对全部绑定，不访问数据库。

    Args:
        catalog: 能力目录。
        path: 实例文件。

    Returns:
        已核对的实例。

    Raises:
        ConfigurationError: 文件或绑定有问题，列出全部问题。
    """
    try:
        entries = InstanceFile.model_validate(tomllib.loads(path.read_text("utf-8"))).instances
    except (OSError, ValidationError, tomllib.TOMLDecodeError) as error:
        raise ConfigurationError([f"{path}: {error}"]) from error
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        if (entry.tenant, entry.id) in seen:
            problems.append(f"实例 {entry.tenant}/{entry.id}: 重复")
        seen.add((entry.tenant, entry.id))
        row = {
            "tenant_id": entry.tenant,
            "instance_id": entry.id,
            "app_id": entry.application,
            "config": entry.config,
        }
        try:
            resolve(catalog, row)
        except ConfigurationError as error:
            problems += error.problems
    problems += _dangling_starts(entries)
    if problems:
        raise ConfigurationError(problems)
    return entries


def _dangling_starts(entries: list[InstanceEntry]) -> list[str]:
    """找出指向不存在或不匹配实例的长任务绑定。

    Args:
        entries: 全部实例。

    Returns:
        每个问题一行说明。
    """
    applications = {(entry.tenant, entry.id): entry.application for entry in entries}
    return [
        f"实例 {entry.tenant}/{entry.id}: starts 中的 {name} 指向的实例 {target} 不是该应用"
        for entry in entries
        for name, target in entry.config.get("starts", {}).items()
        if applications.get((entry.tenant, target)) != name
    ]


async def publish(catalog: Catalog, control: ControlStore, entries: list[InstanceEntry]) -> None:
    """登记发布版本、连接器与应用实例。新任务随即使用新版本，运行中的任务不受影响。

    Args:
        catalog: 能力目录。
        control: 使用控制面角色的配置存取。
        entries: 已核对的实例。
    """
    for name in catalog.applications:
        manifest = catalog.manifest(name)
        await control.register_release(catalog.release_id(name), name, manifest, digest(manifest))
    for (operation, environment), bound in catalog.connectors.items():
        await control.register_connector(operation, environment, bound.connector.capability)
    for entry in entries:
        await control.save_instance(
            InstanceRow(
                tenant_id=entry.tenant,
                instance_id=entry.id,
                release_id=catalog.release_id(entry.application),
                config=entry.config,
                max_running=entry.max_running,
                max_queued=entry.max_queued,
                enabled=entry.enabled,
            )
        )
