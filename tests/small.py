"""用最少的声明搭出一套框架进程，供只关心内核行为的测试使用。"""

import asyncio
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agentweft.adapters.langgraph import FlowContext, run_flow
from agentweft.contracts import (
    Action,
    Application,
    ApprovalMode,
    ApprovalPolicy,
    Budget,
    CallContext,
    ConnectorCapability,
    LookupResult,
    Mode,
    Recovery,
    Run,
)
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.services import Platform
from agentweft.testing import Stack, Users

# 由角色得出连接串。
type Dsn = Callable[[str], str]


# 只含文字的输入与输出。
class Text(BaseModel):
    # 内容。
    text: str = ""


async def operate(dsn: str, *arguments: str) -> int:
    """像运维人员一样执行一条框架命令。

    Args:
        dsn: 连接串。
        arguments: 命令与参数。

    Returns:
        退出码。
    """
    process = await asyncio.create_subprocess_exec(
        *(sys.executable, "-m", "agentweft", *arguments), env={**os.environ, "AGENTWEFT_DSN": dsn}
    )
    return await process.wait()


class Downstream:
    """能按幂等键查询结果的下游。

    Attributes:
        capability: 恢复能力。
        submitted: 收到的幂等键，按先后顺序。
        received: 收到第一次提交后被设置。
        delay_s: 每次提交的耗时，单位秒。
    """

    def __init__(self, *, timeout_s: float = 5.0, delay_s: float = 0.0) -> None:
        """创建没有任何记录的下游。

        Args:
            timeout_s: 声明的单次时限，单位秒。
            delay_s: 每次提交的耗时，单位秒。
        """
        self.capability = ConnectorCapability(Recovery.LOOKUP, 0.0, timeout_s)
        self.submitted: list[str] = []
        self.received = asyncio.Event()
        self.delay_s = delay_s

    async def submit(self, ctx: CallContext, idempotency_key: str, data: Text) -> Text:
        """记录并返回回执。

        Args:
            ctx: 调用上下文。
            idempotency_key: 幂等键。
            data: 参数。

        Returns:
            与参数相同的回执。
        """
        self.submitted.append(idempotency_key)
        self.received.set()
        await asyncio.sleep(self.delay_s)
        return data

    async def lookup(
        self, ctx: CallContext, idempotency_key: str, data: Text
    ) -> LookupResult[Text]:
        """查询是否收到过提交。

        Args:
            ctx: 调用上下文。
            idempotency_key: 幂等键。
            data: 参数。

        Returns:
            查询结果。
        """
        return LookupResult(data if idempotency_key in self.submitted else None, conclusive=True)


async def action_until(stack: Stack, action_id: str, *states: str) -> dict[str, Any]:
    """等待写动作到达指定状态。

    Args:
        stack: 框架进程。
        action_id: 动作编号。
        states: 期望的状态。

    Returns:
        动作内容。
    """
    limit = time.monotonic() + 15
    async with stack.client("alice") as client:
        while True:
            action: dict[str, Any] = (await client.get(f"/v1/actions/{action_id}")).json()
            if action["state"] in states:
                return action
            assert time.monotonic() < limit, action
            await asyncio.sleep(0.05)


def write_action(name: str) -> Action[Text, Text]:
    """声明一个不需要审批的写动作，参数内容就是业务键。

    Args:
        name: 名称。

    Returns:
        写动作声明。
    """
    return Action(
        name=name,
        description="测试写入",
        permission="demo",
        input=Text,
        receipt=Text,
        business_key=lambda data: data.text,
        approval=ApprovalPolicy(ApprovalMode.NONE),
    )


def proposing(*actions: Action[Text, Text]) -> Any:
    """生成一个登记写动作后立即结束的长任务入口。

    Args:
        actions: 可用的写动作。输入的格式为 `动作名 业务键`。

    Returns:
        业务入口，结果是动作编号。
    """
    known = {action.name: action for action in actions}

    async def handler(run: Run, data: Text) -> Text:
        """登记一个写动作。"""
        name, key = data.text.split()
        ticket = await run.propose(known[name], Text(text=key))
        return Text(text=str(ticket.action_id))

    return handler


def application(
    name: str, handler: Any, mode: Mode = Mode.DURABLE, **options: Any
) -> Application[Text, Any]:
    """声明一个测试应用。

    Args:
        name: 名称，同时用作实例编号。
        handler: 业务入口。
        mode: 执行方式。
        options: 其他声明。

    Returns:
        应用声明。
    """
    defaults: dict[str, Any] = {"output": Text, "budget": Budget(wall_s=60, tool_calls=10)}
    return Application(
        name=name,
        permission="demo",
        input=Text,
        handler=handler,
        mode=mode,
        **(defaults | options),
    )


def one_node(node: Any) -> Any:
    """把一个函数包装成只有一个节点的长任务入口。

    Args:
        node: LangGraph 节点，参数为流程状态与运行环境。

    Returns:
        业务入口。
    """

    async def handler(run: Run, data: Text) -> Text:
        """运行只有一个节点的流程。"""
        graph = StateGraph(Text, FlowContext)
        graph.add_node("only", node)
        graph.add_edge(START, "only")
        graph.add_edge("only", END)
        return await run_flow(run, graph, data)

    return handler


def running(
    dsn: Dsn,
    *applications: Application[Any, Any],
    connectors: Sequence[tuple[Action[Any, Any], Any]] = (),
    config: Mapping[str, dict[str, Any]] | None = None,
    users: Users | None = None,
    lease_s: float = 30.0,
) -> AbstractAsyncContextManager[Stack]:
    """为每个应用建立一个同名实例，并启动全部框架进程。

    Args:
        dsn: 由角色得出连接串。
        applications: 应用。
        connectors: 写动作与它的连接器。
        config: 应用名到实例配置。
        users: 用户与权限；None 表示 alice 与 bob 都拥有 `demo`。
        lease_s: 长任务租约时长，单位秒。

    Returns:
        框架进程的上下文管理器。
    """
    catalog = Catalog("1.0.0")
    for item in applications:
        catalog.add(item)
    for action, connector in connectors:
        catalog.connector(action, connector, environment="simulator")
    # 写动作只需要声明连接器，绑定由这里补全。
    bound = {action.name: {"environment": "simulator"} for action, _ in connectors}
    known = users or Users({"alice": {"demo"}, "bob": {"demo"}})
    entries = [
        InstanceEntry(
            tenant="local",
            id=item.name,
            application=item.name,
            config=(config or {}).get(item.name, {})
            | ({"actions": {a.name: bound[a.name] for a in item.actions}} if item.actions else {}),
        )
        for item in applications
    ]
    platform = Platform(catalog=catalog, identity=known, access=known)
    return Stack.running(platform, entries, dsn, lease_s=lease_s)
