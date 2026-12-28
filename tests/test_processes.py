"""真实的多进程环境：强行结束进程后，任务继续完成，写入不丢失也不重复。"""

import shutil
import signal
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import psycopg
import pytest

from agentweft.testing.postgres import PRISTINE, LocalPostgres
from tools.devstack import Layout, Service


class Processes:
    """一套独立的真实进程。

    Attributes:
        layout: 数据库、目录与端口。
        services: 按名称索引的进程。
    """

    def __init__(self, layout: Layout) -> None:
        """定义进程，不启动。

        Args:
            layout: 数据库、目录与端口。
        """
        self.layout = layout
        self.services: dict[str, Service] = {item.name: item for item in layout.services()}

    def client(self, service: str, user: str = "nobody") -> httpx2.Client:
        """创建指向某个进程的客户端。

        Args:
            service: 进程名称。
            user: 用户名。

        Returns:
            通过 Unix 套接字访问的客户端。
        """
        transport = httpx2.HTTPTransport(uds=str(self.services[service].file("sock")))
        headers = {"Authorization": f"Bearer {user}"}
        return httpx2.Client(
            transport=transport, base_url="http://local", headers=headers, timeout=20
        )

    def behave(self, **behaviour: Any) -> None:
        """设置下游的行为。

        Args:
            behaviour: 故障、幂等或响应快慢。
        """
        with self.client("downstream") as client:
            client.put("/_sim/behaviour", json=behaviour).raise_for_status()

    def written(self) -> list[dict[str, Any]]:
        """列出下游实际生效的写入。

        Returns:
            记录。
        """
        with self.client("downstream") as client:
            records: list[dict[str, Any]] = client.get("/_sim/records").json()
            return records

    def start_run(self) -> str:
        """由 alice 启动一次发布。

        Returns:
            任务编号。
        """
        with self.client("api", "alice") as client:
            reply = client.post(
                "/v1/apps/notice-publishing/runs",
                json={"input": {"text": f"公告{uuid.uuid4().hex}"}},
                headers={"Idempotency-Key": uuid.uuid4().hex},
            )
            return str(reply.raise_for_status().json()["run_id"])

    def run(self, run_id: str) -> dict[str, Any]:
        """查询任务。

        Args:
            run_id: 任务编号。

        Returns:
            任务内容。
        """
        with self.client("api", "alice") as client:
            view: dict[str, Any] = client.get(f"/v1/runs/{run_id}").json()
            return view

    def approve_next(self) -> None:
        """由 bob 批准第一项待审批的动作。"""
        with self.client("api", "bob") as client:
            item = client.get("/v1/approvals").json()[0]
            client.post(
                f"/v1/approvals/{item['approval_id']}/decision",
                json={"approve": True, "params_digest": item["params_digest"]},
            ).raise_for_status()


def until(condition: Callable[[], Any], limit_s: float = 20) -> Any:
    """等待条件成立。

    Args:
        condition: 返回真值表示成立。
        limit_s: 最长等待时间，单位秒。

    Returns:
        条件的返回值。
    """
    deadline = time.monotonic() + limit_s
    while not (value := condition()):
        assert time.monotonic() < deadline, "等待超时"
        time.sleep(0.05)
    return value


@pytest.fixture
def processes(postgres: LocalPostgres) -> Iterator[Processes]:
    """启动一套真实进程，结束时全部停止。

    Args:
        postgres: 会话级临时数据库。

    Yields:
        已就绪的进程。
    """
    name = f"processes_{uuid.uuid4().hex[:8]}"
    postgres.clone(name, PRISTINE)
    runtime = Path(tempfile.mkdtemp(prefix="aw-run-", dir="/tmp"))
    layout = Layout(
        database=postgres, name=name, runtime=runtime, api_port="0", sim_port="0", lease_s=2
    )
    layout.publish()
    running = Processes(layout)
    try:
        for service in running.services.values():
            service.start()
        yield running
    finally:
        for service in reversed(running.services.values()):
            service.stop()
        shutil.rmtree(runtime)


def test_killed_worker_is_replaced(processes: Processes) -> None:
    """Worker 在调用模型时被强行结束，新的 Worker 在租约到期后接手，任务照常完成。"""
    processes.behave(delay_s=1)
    run_id = processes.start_run()
    until(lambda: processes.run(run_id)["state"] == "running")
    worker = processes.services["worker"]
    worker.signal(signal.SIGKILL)
    until(lambda: not worker.alive())
    processes.behave(delay_s=0)
    worker.start()
    until(lambda: processes.run(run_id)["state"] == "waiting")
    processes.approve_next()
    done = until(lambda: (run := processes.run(run_id))["finished_at"] and run)
    assert done["state"] == "succeeded"
    assert [item["record_id"] for item in processes.written()] == [done["output"]["record_id"]]


def test_killed_executor_never_writes_twice(processes: Processes) -> None:
    """执行器在下游已经生效、回执尚未返回时被强行结束，新的执行器通过对账取得回执。"""
    run_id = processes.start_run()
    until(lambda: processes.run(run_id)["state"] == "waiting")
    processes.behave(delay_s=4)
    processes.approve_next()
    until(processes.written)
    executor = processes.services["executor"]
    executor.signal(signal.SIGKILL)
    until(lambda: not executor.alive())
    processes.behave(delay_s=0)
    executor.start()
    # 租约按连接器时限计算，约半分钟。这里直接让它到期，代替等待。
    owner = processes.layout.database.dsn(name=processes.layout.name)
    with psycopg.connect(owner) as connection:
        connection.execute("UPDATE agentweft.actions SET lease_until = clock_timestamp()")
    done = until(lambda: (run := processes.run(run_id))["finished_at"] and run, 40)
    assert done["state"] == "succeeded"
    assert len(processes.written()) == 1


def test_processes_stop_in_time_when_asked(processes: Processes) -> None:
    """收到终止信号后，空闲的进程在几秒内退出。"""
    for name in ("executor", "worker", "api"):
        started = time.monotonic()
        processes.services[name].stop()
        assert time.monotonic() - started < 8, name


def test_open_subscriptions_do_not_delay_the_stop(processes: Processes) -> None:
    """有人正在订阅任务事件时，接口进程仍在几秒内退出；订阅正常结束，客户端可以带着序号重新连接。"""
    run_id = processes.start_run()
    until(lambda: processes.run(run_id)["state"] == "waiting")
    with (
        processes.client("api", "alice") as client,
        client.stream("GET", f"/v1/runs/{run_id}/events") as reply,
    ):
        lines = reply.iter_lines()
        next(lines)
        started = time.monotonic()
        processes.services["api"].stop()
        assert time.monotonic() - started < 8
        # 连接被强行切断时，这里会抛出异常。
        list(lines)


def test_streamed_answer_arrives_piece_by_piece(processes: Processes) -> None:
    """经过真实网络服务时，流式回答逐段到达，最后一条带有业务结果与用量。"""
    kinds = []
    with (
        processes.client("api", "alice") as client,
        client.stream(
            "POST",
            "/v1/apps/notice-ask/stream",
            json={"input": {"text": "几点开放"}, "session_id": str(uuid.uuid4())},
        ) as reply,
    ):
        for line in reply.iter_lines():
            if line.startswith("event: "):
                kinds.append(line.removeprefix("event: "))
    assert kinds.count("text.delta") >= 2
    assert kinds[-1] == "run.succeeded"
