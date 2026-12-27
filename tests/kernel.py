"""以真实运行角色调用数据库函数的测试辅助。并发调用各用一条连接，模拟多个进程。"""

import json
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import psycopg

from agentweft.testing.postgres import LocalPostgres

# 免审批提案的审批参数。
NO_APPROVAL = None


class Access:
    """以指定账号访问临时数据库。可被多个线程同时使用。

    Attributes:
        database: 临时数据库。
        tenant: 接口账号可见的租户编号。
    """

    def __init__(self, database: LocalPostgres, tenant: str) -> None:
        """绑定数据库与租户，不立即建立连接。

        Args:
            database: 临时数据库。
            tenant: 租户编号。
        """
        self.database = database
        self.tenant = tenant
        # 按账号存放空闲连接；列表的 append 与 pop 是原子操作，可以跨线程使用。
        self._idle: dict[str, list[psycopg.Connection[Any]]] = defaultdict(list)

    def close(self) -> None:
        """关闭全部空闲连接。调用时不得仍有查询在执行。"""
        for connections in self._idle.values():
            for connection in connections:
                connection.close()

    @contextmanager
    def connection(self, login: str) -> Iterator[psycopg.Connection[Any]]:
        """借用一条连接，用完归还。没有空闲连接时新建。

        Args:
            login: 登录账号，决定数据库权限。

        Yields:
            自动提交的连接；新建时已设置本测试的租户。
        """
        try:
            connection = self._idle[login].pop()
        except IndexError:
            connection = psycopg.connect(self.database.dsn(login), autocommit=True)
            connection.execute(
                "SELECT set_config('agentweft.tenant_id', %s, false)", (self.tenant,)
            )
        try:
            yield connection
        finally:
            self._idle[login].append(connection)

    def query(self, login: str, statement: str, *args: object) -> list[tuple[Any, ...]]:
        """以指定账号执行语句。

        Args:
            login: 登录账号。
            statement: SQL 语句。
            args: 语句参数。

        Returns:
            全部结果行；没有结果集时为空列表。
        """
        with self.connection(login) as connection:
            cursor = connection.execute(statement.encode(), args)
            return cursor.fetchall() if cursor.description else []

    def admin(self, statement: str, *args: object) -> list[tuple[Any, ...]]:
        """以控制面账号执行语句。

        Args:
            statement: SQL 语句。
            args: 语句参数。

        Returns:
            全部结果行。
        """
        return self.query("dev_admin", statement, *args)

    def owner(self, statement: str, *args: object) -> list[tuple[Any, ...]]:
        """以所有者账号执行语句，只用于模拟时间流逝和检查内部状态。

        Args:
            statement: SQL 语句。
            args: 语句参数。

        Returns:
            全部结果行。
        """
        return self.query("aw_owner", statement, *args)


class Kernel(Access):
    """一个租户的内核访问对象，封装常用的数据库函数调用。

    Attributes:
        release: 本测试专用的发布版本编号，保证 Worker 不会领到其他测试的任务。
        operation: 本测试专用的写动作，保证执行器不会领到其他测试的动作。
    """

    def __init__(self, database: LocalPostgres) -> None:
        """准备租户、发布版本与连接器。

        Args:
            database: 临时数据库。
        """
        super().__init__(database, f"t-{uuid.uuid4().hex[:8]}")
        self.release = f"r-{self.tenant}"
        self.operation = f"order.create.{self.tenant}"
        self.admin(
            "INSERT INTO agentweft.releases (release_id, app_id, manifest, manifest_digest) "
            "VALUES (%s, 'demo', '{}', 'd')",
            self.release,
        )
        self.admin(
            "INSERT INTO agentweft.connectors (operation, environment, recovery, settle) "
            "VALUES (%s, 'simulator', 'lookup', '1 s')",
            self.operation,
        )
        self.add_instance("main")

    def add_instance(self, name: str, max_running: int = 100, max_queued: int = 10_000) -> None:
        """新增一个应用实例。

        Args:
            name: 实例编号。
            max_running: 同时运行上限。
            max_queued: 排队上限。
        """
        self.admin(
            "INSERT INTO agentweft.app_instances "
            "(tenant_id, instance_id, release_id, max_running, max_queued) "
            "VALUES (%s, %s, %s, %s, %s)",
            *(self.tenant, name, self.release, max_running, max_queued),
        )

    def accept(self, key: str, instance: str = "main", digest: str = "d") -> tuple[uuid.UUID, bool]:
        """受理一个任务。

        Args:
            key: 请求键。
            instance: 实例编号。
            digest: 输入摘要。

        Returns:
            任务编号，以及是否新建。
        """
        row = self.query(
            "dev_api",
            "SELECT * FROM agentweft.accept_run(%s, %s, 'user', 'auth', %s, '{}', %s)",
            *(self.tenant, instance, key, digest),
        )[0]
        return row[0], row[1]

    def claim(
        self, claim: str = "w", lease: str = "30 s", repeated: bool = False
    ) -> tuple[uuid.UUID, int] | None:
        """领取一个任务。

        Args:
            claim: 领取编号。
            lease: 租约时长。
            repeated: 是否沿用上一次的编号。

        Returns:
            任务编号与租约代次；没有可领取的任务为 None。
        """
        rows = self.query(
            "dev_worker",
            "SELECT run_id, lease_epoch FROM agentweft.claim_run(%s, %s, %s::interval, %s)",
            *(claim, [self.release], lease, repeated),
        )
        return (rows[0][0], rows[0][1]) if rows else None

    def running(self, key: str = "k") -> tuple[uuid.UUID, int]:
        """受理并领取一个任务。

        Args:
            key: 请求键。

        Returns:
            任务编号与租约代次。
        """
        self.accept(key)
        claimed = self.claim()
        assert claimed is not None
        return claimed

    def propose(
        self,
        run: tuple[uuid.UUID, int] | None,
        key: str,
        digest: str = "d",
        approval: dict[str, object] | None = NO_APPROVAL,
        subject: str = "user",
    ) -> tuple[uuid.UUID, str, bool]:
        """登记写动作提案。

        Args:
            run: 任务编号与代次；None 表示由工具网关发起。
            key: 业务键。
            digest: 参数摘要。
            approval: 审批要求；None 表示免审批。
            subject: 发起人。

        Returns:
            动作编号、状态，以及是否新建。
        """
        run_id, epoch = run or (None, None)
        row = self.query(
            "dev_worker" if run else "dev_api",
            "SELECT * FROM agentweft.propose_action(%s, %s, %s, 'main', %s, 'auth', %s, "
            "'simulator', %s, '{}', %s, NULL, %s)",
            *(self.tenant, run_id, epoch, subject, self.operation, key, digest),
            json.dumps(approval) if approval else None,
        )[0]
        return row[0], row[1], row[2]

    def claim_action(
        self, mode: str = "dispatch", lease: str = "30 s", repeated: bool = False
    ) -> tuple[uuid.UUID, int]:
        """领取一个动作，断言一定能领到。

        Args:
            mode: `dispatch` 或 `reconcile`。
            lease: 租约时长。
            repeated: 是否沿用上一次的编号。

        Returns:
            动作编号与代次。
        """
        rows = self.query(
            "dev_executor",
            "SELECT action_id, lease_epoch FROM agentweft.claim_action('x', %s, %s, 'simulator', "
            "%s::interval, %s)",
            *(mode, [self.operation], lease, repeated),
        )
        assert rows, "没有可领取的动作"
        return rows[0][0], rows[0][1]

    def settle(self, action: tuple[uuid.UUID, int], outcome: str) -> bool:
        """写回动作结果。

        Args:
            action: 动作编号与代次。
            outcome: 结果类型。

        Returns:
            结果是否被采用。
        """
        receipt = json.dumps({"order_no": "A1"}) if outcome == "succeeded" else None
        rows = self.query(
            "dev_executor",
            "SELECT agentweft.settle_action(%s, %s, %s, 'x', %s, %s, NULL)",
            *(self.tenant, action[0], action[1], outcome, receipt),
        )
        return bool(rows[0][0])

    def park(self, run: tuple[uuid.UUID, int], waits: Sequence[dict[str, object]]) -> str:
        """让任务进入等待。

        Args:
            run: 任务编号与代次。
            waits: 全部等待条件。

        Returns:
            任务的新状态。
        """
        rows = self.query(
            "dev_worker",
            "SELECT agentweft.park_run(%s, %s, %s, %s)",
            *(self.tenant, run[0], run[1], json.dumps(waits, default=str)),
        )
        return str(rows[0][0])

    def finish(self, run: tuple[uuid.UUID, int]) -> None:
        """以成功状态结束任务。

        Args:
            run: 任务编号与代次。
        """
        self.query(
            "dev_worker",
            "SELECT agentweft.finish_run(%s, %s, %s, 'succeeded', '{}', NULL)",
            *(self.tenant, *run),
        )

    def run_state(self, run_id: uuid.UUID) -> str:
        """读取任务状态。

        Args:
            run_id: 任务编号。

        Returns:
            任务状态。
        """
        rows = self.owner("SELECT state FROM agentweft.runs WHERE run_id = %s", run_id)
        return str(rows[0][0])

    def action_state(self, action_id: uuid.UUID) -> str:
        """读取动作状态。

        Args:
            action_id: 动作编号。

        Returns:
            动作状态。
        """
        rows = self.owner("SELECT state FROM agentweft.actions WHERE action_id = %s", action_id)
        return str(rows[0][0])


def wait_until_blocked(kernel: Kernel) -> None:
    """等到有一条连接正在等待行锁，用来固定并发顺序。

    Args:
        kernel: 内核访问对象。
    """
    deadline = time.monotonic() + 5
    statement = "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock'"
    while kernel.owner(statement) == [(0,)]:
        assert time.monotonic() < deadline, "没有出现预期的锁等待"
        time.sleep(0.01)


def together(jobs: Sequence[Callable[[], object]]) -> list[object]:
    """让多个调用在独立线程中同时开始。

    Args:
        jobs: 无参数的调用。

    Returns:
        与输入顺序一致的结果；失败的位置是异常对象。
    """
    barrier = threading.Barrier(len(jobs))

    def run(job: Callable[[], object]) -> object:
        """等待全部线程就绪后执行一个调用。

        Args:
            job: 无参数的调用。

        Returns:
            调用结果或异常。
        """
        barrier.wait()
        try:
            return job()
        except Exception as error:
            return error

    with ThreadPoolExecutor(len(jobs)) as pool:
        return list(pool.map(run, jobs))


def sqlstate(outcome: object) -> str | None:
    """取出数据库错误码。

    Args:
        outcome: 调用结果或异常。

    Returns:
        错误码；不是数据库错误时为 None。
    """
    return outcome.sqlstate if isinstance(outcome, psycopg.Error) else None
