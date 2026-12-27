"""在一个进程内运行接口、Worker 与执行器，用来测试长任务、审批与写动作。需要 PostgreSQL。"""

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from typing import Any, Self

import httpx2
from pydantic import BaseModel

from agentweft.adapters.checkpoint import CHECKPOINT_SCHEMA
from agentweft.kernel.canonical import to_json
from agentweft.kernel.delivery import Patience
from agentweft.kernel.executor import Executor
from agentweft.kernel.publication import InstanceEntry, publish
from agentweft.kernel.services import Platform, Services, assemble
from agentweft.kernel.upkeep import upkeep
from agentweft.kernel.worker import Worker
from agentweft.server.app import create_app
from agentweft.storage.control import ControlStore
from agentweft.storage.database import Database

# 查询任务状态的间隔，单位秒。
_POLL_S = 0.05
# 停止 Worker 时等待任务完成的时间，单位秒。
_DRAIN_S = 0.5


class Stack:
    """一套完整的框架进程。

    Attributes:
        base: 接口地址，只在进程内有效。
        transport: 直接调用接口应用的传输方式，不占用端口。
        worker: 长任务执行者。
        executor: 写动作执行器。
        services: Worker 使用的内核对象。
    """

    def __init__(self, transport: httpx2.ASGITransport, worker: Worker, executor: Executor) -> None:
        """绑定各组件。请使用 `running`。

        Args:
            transport: 接口的传输方式。
            worker: 长任务执行者。
            executor: 写动作执行器。
        """
        self.base = "http://stack"
        self.transport = transport
        self.worker = worker
        self.executor = executor
        self.services: Services = worker.services

    @classmethod
    @asynccontextmanager
    async def running(
        cls,
        platform: Platform,
        entries: Iterable[InstanceEntry],
        dsn: Callable[[str], str],
        *,
        lease_s: float = 30.0,
        patience: Patience | None = None,
    ) -> AsyncIterator[Self]:
        """发布应用实例并启动全部组件，退出时停止。

        Args:
            platform: 平台装配。
            entries: 应用实例。
            dsn: 由角色得出数据库连接串，角色为 `api`、`worker`、`executor`、`admin`。
            lease_s: 长任务租约时长，单位秒。
            patience: 写动作自动处理的界限；None 表示使用默认值。

        Yields:
            已就绪的组件。
        """
        await _publish(platform, list(entries), dsn("admin"))
        app = create_app(platform, dsn("api"))
        async with (
            app.router.lifespan_context(app),
            _services(platform, dsn("worker"), checkpoints=True) as working,
            _services(platform, dsn("executor")) as executing,
        ):
            worker = Worker(working, f"worker-{uuid.uuid4().hex[:8]}", lease_s=lease_s)
            executor = Executor(
                executing,
                f"executor-{uuid.uuid4().hex[:8]}",
                platform.environment,
                slots=2,
                patience=patience or Patience(),
            )
            jobs = [asyncio.create_task(worker.run()), asyncio.create_task(executor.run())]
            try:
                yield cls(httpx2.ASGITransport(app=app), worker, executor)
            finally:
                worker.stop(_DRAIN_S)
                executor.stop()
                await asyncio.gather(*jobs)

    def client(self, user: str) -> httpx2.AsyncClient:
        """创建代表某个用户的客户端，配合 `Users` 使用。

        Args:
            user: 用户名。

        Returns:
            HTTP 客户端，用完需要关闭。
        """
        return httpx2.AsyncClient(
            transport=self.transport,
            base_url=self.base,
            headers={"Authorization": f"Bearer {user}"},
            timeout=30,
        )

    async def start(
        self,
        user: str,
        instance: str,
        data: BaseModel | Mapping[str, Any],
        key: str | None = None,
    ) -> str:
        """启动一个长任务。

        Args:
            user: 发起人。
            instance: 应用实例编号。
            data: 应用输入。
            key: 请求键；None 表示自动生成。

        Returns:
            任务编号。

        Raises:
            AssertionError: 接口拒绝了请求。
        """
        async with self.client(user) as client:
            reply = await client.post(
                f"/v1/apps/{instance}/runs",
                json={"input": to_json(data) if isinstance(data, BaseModel) else dict(data)},
                headers={"Idempotency-Key": key or f"test-{uuid.uuid4().hex}"},
            )
        return str(_accepted(reply).json()["run_id"])

    async def wait(
        self, user: str, run_id: str, *states: str, timeout_s: float = 20.0
    ) -> dict[str, Any]:
        """等待任务到达指定状态。

        Args:
            user: 有权查看任务的用户。
            run_id: 任务编号。
            states: 期望的状态，例如 `waiting`、`failed`；省略时期望任务成功。
            timeout_s: 最长等待时间，单位秒。

        Returns:
            任务内容。

        Raises:
            AssertionError: 超时，或任务以其他状态结束。
        """
        limit = time.monotonic() + timeout_s
        async with self.client(user) as client:
            while True:
                run: dict[str, Any] = _accepted(await client.get(f"/v1/runs/{run_id}")).json()
                if run["state"] in (states or ("succeeded",)):
                    return run
                if run["finished_at"] or time.monotonic() > limit:
                    raise AssertionError(f"任务状态为 {run['state']}，错误 {run['error']}")
                await asyncio.sleep(_POLL_S)

    async def answer(self, user: str, run_id: str, value: BaseModel | Mapping[str, Any]) -> None:
        """回答任务正在等待的输入，对应 `wait_for_input`。

        Args:
            user: 回答的用户。
            run_id: 任务编号，必须已进入 `waiting` 状态，并且只在等待一项输入。
            value: 输入内容。

        Raises:
            AssertionError: 任务没有在等待输入，或接口拒绝了回答。
        """
        async with self.client(user) as client:
            run = _accepted(await client.get(f"/v1/runs/{run_id}")).json()
            waits = [item["wait_id"] for item in run["waits"] if item["kind"] == "input"]
            if len(waits) != 1:
                raise AssertionError(f"任务状态为 {run['state']}，正在等待 {len(waits)} 项输入")
            body = to_json(value) if isinstance(value, BaseModel) else dict(value)
            path = f"/v1/runs/{run_id}/inputs/{waits[0]}"
            _accepted(await client.post(path, json={"value": body}))

    async def decide(self, user: str, action_id: str, *, approve: bool = True) -> None:
        """以某个用户的身份审批写动作。

        Args:
            user: 审批人。
            action_id: 动作编号。
            approve: 是否批准。

        Raises:
            AssertionError: 该用户看不到这项审批，或接口拒绝了决定。
        """
        async with self.client(user) as client:
            pending = _accepted(await client.get("/v1/approvals")).json()
            mine = [item for item in pending if str(item["action_id"]) == action_id]
            if not mine:
                raise AssertionError(
                    f"{user} 的待审批列表中没有这个写动作：没有它要求的审批角色，或审批已经结束"
                )
            reply = await client.post(
                f"/v1/approvals/{mine[0]['approval_id']}/decision",
                json={"approve": approve, "params_digest": mine[0]["params_digest"]},
            )
        _accepted(reply)


def _accepted(reply: httpx2.Response) -> httpx2.Response:
    """确认请求被接受。失败时带上接口给出的原因，否则只能看到状态码。

    Args:
        reply: 接口的响应。

    Returns:
        原响应。

    Raises:
        AssertionError: 请求被拒绝。
    """
    if reply.is_error:
        raise AssertionError(f"{reply.request.url.path} 返回 {reply.status_code}: {reply.text}")
    return reply


async def _publish(platform: Platform, entries: list[InstanceEntry], dsn: str) -> None:
    """登记发布版本与应用实例。

    Args:
        platform: 平台装配。
        entries: 应用实例。
        dsn: 控制面角色的连接串。
    """
    database = Database(dsn, max_connections=1)
    await database.open()
    try:
        await publish(platform.catalog, ControlStore(database), entries)
    finally:
        await database.close()


@asynccontextmanager
async def _services(
    platform: Platform, dsn: str, *, checkpoints: bool = False
) -> AsyncIterator[Services]:
    """创建一个进程所需的内核对象，并保持后台工作运行。

    Args:
        platform: 平台装配。
        dsn: 数据库连接串。
        checkpoints: 是否需要流程检查点。

    Yields:
        内核对象。
    """
    database = Database(dsn)
    saved = Database(dsn, search_path=CHECKPOINT_SCHEMA) if checkpoints else None
    opened = [item for item in (database, saved) if item is not None]
    for item in opened:
        await item.open()
    try:
        services = assemble(platform, database, saved)
        async with upkeep(services):
            yield services
    finally:
        for item in opened:
            await item.close()
