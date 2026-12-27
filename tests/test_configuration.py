"""启动与发布前的配置核对：每种错误都被拒绝，并指出具体位置。不需要数据库。"""

import asyncio
import dataclasses
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import BaseModel, field_validator

from agentweft.contracts import AgentWeftError, Application, Budget, Mode, OutputPolicy
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.errors import ConfigurationError
from agentweft.kernel.instances import Directory, resolve
from agentweft.kernel.publication import load_instances
from agentweft.storage.control import ControlStore
from examples.notices.ask import ASK
from examples.notices.contracts import PUBLISH, SEARCH
from examples.notices.publishing import PUBLISHING
from tests.notices import INSTANCES, Notices

# 示例实例文件的内容，各用例只改动其中一处。
VALID = INSTANCES.read_text("utf-8")
# 示例中写动作的绑定。
BINDING = '[instances.config.actions."notice.publish.v1"]\nenvironment = "simulator"'
# 示例中模型的绑定。
WRITER = '[instances.config.models.writer]\nclient = "primary"\nmodel = "sim-writer"'


@pytest.mark.parametrize(
    ("before", "after", "problem"),
    [
        (WRITER, "", "notice-ask: 模型角色 writer 没有绑定"),
        ('client = "primary"', 'client = "typo"', "绑定的模型服务 typo 未注册，已注册: primary"),
        (BINDING, "", "notice-publishing: 写动作 notice.publish.v1 没有绑定"),
        (
            '"simulator"',
            '"production"',
            "没有连接器，已用 catalog.connector 注册: simulator",
        ),
        (BINDING, f'{BINDING}\napproval = {{ role = "anyone" }}', "放宽了声明中的要求"),
        (BINDING, f"{BINDING}\n[instances.config.settings]\nx = 1", "没有声明参数"),
        (WRITER, f'{WRITER}\n[instances.config.tools]\ntypo = "x"', "typo 未在应用中声明"),
        (
            'application = "notice.ask"',
            'application = "typo"',
            "typo 未注册，已注册: notice.ask",
        ),
        ('id = "notice-publishing"', 'id = "notice-ask"', "local/notice-ask: 重复"),
        ("max_running = 10", "max_runing = 10", "max_runing"),
    ],
)
def test_incomplete_bindings_are_rejected(
    tmp_path: Path, before: str, after: str, problem: str
) -> None:
    """缺少绑定、放宽审批、拼写错误与重复编号都在发布前发现。"""
    assert before in VALID
    path = tmp_path / "instances.toml"
    path.write_text(VALID.replace(before, after, 1), "utf-8")
    with pytest.raises(ConfigurationError) as caught:
        load_instances(Notices().platform.catalog, path)
    assert problem in str(caught.value)


# 有默认值的应用参数。
class Limits(BaseModel):
    # 天数上限。
    max_days: int = 7


def test_misspelled_settings_are_rejected() -> None:
    """应用参数写错名称时报错，不会悄悄使用默认值；模型自己允许额外字段时除外。"""

    class Open(Limits, extra="allow"):
        """允许额外字段的参数。"""

    for model, accepted in ((Limits, False), (Open, True)):
        catalog = Catalog("1")
        catalog.add(dataclasses.replace(ASK, settings=model, tools=(), models=()))
        row = {"tenant_id": "local", "instance_id": "ask", "app_id": ASK.name}
        config = {"settings": {"max_day": 3}}
        check = partial(resolve, catalog, defaultdict(int, row, config=config))
        if accepted:
            check()
        else:
            with pytest.raises(ConfigurationError, match="max_day Extra"):
                check()


# 校验代码本身有缺陷的应用参数。
class Defective(BaseModel):
    # 单位。
    unit: str

    @field_validator("unit")
    @classmethod
    def convert(cls, value: str) -> str:
        """查表，没有处理查不到的情况。

        Args:
            value: 配置中的单位。

        Returns:
            显示用的单位。
        """
        return {"day": "天"}[value]


class _Control:
    """固定的配置来源：一个实例正常，另一个会使校验代码出错。"""

    async def switches(self) -> set[tuple[str, str, str]]:
        """停用一个写动作。

        Returns:
            停用开关。
        """
        return {("local", "operation", "write.v1")}

    async def instances(self) -> list[dict[str, Any]]:
        """返回两个实例，有问题的在前。

        Returns:
            实例登记内容。
        """
        common = {"tenant_id": "local", "enabled": True, "max_running": 1}
        return [
            defaultdict(str, common, instance_id=name, app_id=name, config={"settings": settings})
            for name, settings in (("bad", {"unit": "week"}), ("good", {}))
        ]


def test_one_defective_instance_does_not_freeze_the_others() -> None:
    """某个应用的校验代码抛出意外错误时，其他实例照常刷新，停用开关照常生效。"""
    catalog = Catalog("1")
    for name, settings in (("bad", Defective), ("good", None)):
        catalog.add(dataclasses.replace(ASK, name=name, settings=settings, tools=(), models=()))
    directory = Directory(catalog, cast(ControlStore, _Control()))
    problems = asyncio.run(directory.refresh())
    assert len(problems) == 1
    assert "local/bad" in problems[0]
    assert "KeyError" in problems[0]
    assert directory.find("local", "good").instance_id == "good"
    with pytest.raises(AgentWeftError):
        directory.require_enabled("local", "operation", "write.v1")


def test_all_problems_are_listed_at_once(tmp_path: Path) -> None:
    """一次列出全部问题，不需要改一处查一次。"""
    path = tmp_path / "instances.toml"
    path.write_text(VALID.replace('client = "primary"', 'client = "typo"'), "utf-8")
    with pytest.raises(ConfigurationError) as caught:
        load_instances(Notices().platform.catalog, path)
    assert len(caught.value.problems) == VALID.count('client = "primary"')


@pytest.mark.parametrize(
    ("application", "changes", "problem"),
    [
        (ASK, {"actions": (PUBLISH,)}, "短请求不能声明写动作"),
        (ASK, {"mode": Mode.DURABLE}, "长任务不能声明会话"),
        (ASK, {"budget": Budget(wall_s=1, tool_calls=1)}, "必须设置令牌预算"),
        (ASK, {"tools": (SEARCH, SEARCH)}, "articles.search.v1 重复声明"),
        (
            ASK,
            {"tools": (dataclasses.replace(SEARCH, output_policy=OutputPolicy.PASSTHROUGH),)},
            "必须允许额外字段",
        ),
    ],
)
def test_contradictory_declarations_are_rejected(
    application: Application[Any, Any], changes: dict[str, Any], problem: str
) -> None:
    """声明自相矛盾时，注册应用即失败。"""
    with pytest.raises(ConfigurationError, match=problem):
        Catalog("1").add(dataclasses.replace(application, **changes))


@pytest.mark.parametrize(
    "register",
    [
        lambda catalog: catalog.add(PUBLISHING),
        lambda catalog: catalog.tool(SEARCH, None),
        lambda catalog: catalog.tool(dataclasses.replace(SEARCH, timeout_s=1), None, ref="other"),
        lambda catalog: catalog.connector(PUBLISH, None, environment="simulator"),
        lambda catalog: catalog.model("primary", None),
    ],
    ids=["应用", "工具实现", "同名异义的工具", "连接器", "模型服务"],
)
def test_duplicate_registrations_are_rejected(register: Callable[[Catalog], None]) -> None:
    """重名不会悄悄覆盖先注册的内容。"""
    with pytest.raises(ConfigurationError):
        register(Notices().platform.catalog)


def test_tool_with_several_implementations_must_be_chosen(tmp_path: Path) -> None:
    """同一工具有多个实现时必须明确选择，选定后只使用它。"""
    catalog = Notices().platform.catalog
    catalog.tool(SEARCH, catalog.handlers[SEARCH.name]["default"], ref="backup")
    path = tmp_path / "instances.toml"
    ask_only = "[[instances]]".join(VALID.split("[[instances]]")[:2])
    path.write_text(ask_only, "utf-8")
    with pytest.raises(ConfigurationError, match="有 2 个实现"):
        load_instances(catalog, path)
    path.write_text(f'{ask_only}\n[instances.config.tools]\n"{SEARCH.name}" = "backup"', "utf-8")
    assert len(load_instances(catalog, path)) == 1
