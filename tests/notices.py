"""用公告示例搭建被测环境：进程内的下游模拟器、预先写好的模型回复，以及完整的框架进程。"""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2

from agentweft.contracts import Principal, Recovery
from agentweft.kernel.delivery import Patience
from agentweft.kernel.publication import load_instances
from agentweft.testing import Bench, ScriptedModel, Stack, Users, reply_json
from downstream_sim.app import create_app
from examples.notices.platform import USERS, build_platform

# 示例的实例文件。
INSTANCES = Path(__file__).resolve().parents[1] / "examples" / "notices" / "instances.toml"
# 模拟器的地址。MCP 服务会核对请求头中的主机名，因此不能随意填写。
ADDRESS = "http://127.0.0.1:8710"
# 一份草稿回复。
DRAFT = reply_json({"title": "消防演练", "body": "周五下午三点开始。"})


class Notices:
    """一套独立的示例环境。

    Attributes:
        simulator: 下游模拟器。
        downstream: 指向下游模拟器的客户端。
        model: 模型，测试可以随时追加回复。
        users: 用户与权限，测试可以随时修改。
        platform: 平台装配。
        entries: 应用实例。
    """

    def __init__(
        self, *steps: Any, always: Any = None, recovery: Recovery = Recovery.IDEMPOTENT_KEY
    ) -> None:
        """搭建环境。

        Args:
            steps: 模型依次给出的回复。
            always: 回复用完之后一直使用的回复。
            recovery: 写动作的恢复手段。
        """
        self.simulator = create_app()
        self.downstream = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=self.simulator), base_url=ADDRESS
        )
        self.model = ScriptedModel(*steps, always=always)
        self.users = Users(USERS)
        self.platform = build_platform(
            self.downstream, self.model, users=self.users, recovery=recovery
        )
        self.entries = load_instances(self.platform.catalog, INSTANCES)

    def principal(self, name: str = "alice") -> Principal:
        """取得一个用户的主体。

        Args:
            name: 用户名。

        Returns:
            主体。
        """
        return self.users.principal(name)

    async def bench(self) -> Bench:
        """创建短请求测试台。

        Returns:
            测试台。
        """
        return await Bench.create(self.platform, self.entries)

    @asynccontextmanager
    async def stack(
        self, dsn: Callable[[str], str], *, lease_s: float = 30.0, patience: Patience | None = None
    ) -> AsyncIterator[Stack]:
        """启动完整的框架进程。

        Args:
            dsn: 由角色得出连接串。
            lease_s: 租约时长，单位秒。
            patience: 写动作自动处理的界限。

        Yields:
            已就绪的组件。
        """
        async with Stack.running(
            self.platform, self.entries, dsn, lease_s=lease_s, patience=patience
        ) as stack:
            yield stack

    async def behave(self, **behaviour: Any) -> None:
        """设置下游的故障与幂等行为。

        Args:
            behaviour: `faults` 或 `keyed`。
        """
        reply = await self.downstream.put("/_sim/behaviour", json=behaviour)
        reply.raise_for_status()

    async def written(self) -> list[dict[str, Any]]:
        """列出下游实际生效的写入。

        Returns:
            按发生顺序排列的记录。
        """
        records: list[dict[str, Any]] = (await self.downstream.get("/_sim/records")).json()
        return records


async def publish(notices: Notices, stack: Stack, **topic: Any) -> tuple[str, str]:
    """由 alice 启动一次发布，等到提案已登记。

    Args:
        notices: 示例环境。
        stack: 框架进程。
        topic: 任务输入的附加字段。

    Returns:
        任务编号与动作编号。
    """
    if not notices.model.steps:
        notices.model.steps.append(DRAFT)
    run_id = await stack.start("alice", "notice-publishing", {"text": "通知消防演练", **topic})
    run = await stack.wait("alice", run_id, "waiting")
    return run_id, str(run["waits"][0]["action_id"])
