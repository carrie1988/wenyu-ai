"""命令行入口。

用法: python -m agentweft <命令> [模块:平台对象] [选项]

平台对象是 `agentweft.kernel.services.Platform` 的实例，例如 `examples.platform:platform`。
数据库连接串来自环境变量 `AGENTWEFT_DSN`，各进程使用自己角色的账号。
观测数据的地址使用 OpenTelemetry 标准环境变量，例如 `OTEL_EXPORTER_OTLP_ENDPOINT`。
`AGENTWEFT_LOG_LEVEL` 设置日志级别，本地开发时设为 DEBUG 可以看到意外错误的完整说明。
"""

import argparse
import asyncio
import importlib
import json
import logging
import math
import os
import signal
import socket
import sys
import threading
from collections.abc import Callable, Coroutine, Sequence
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

import uvicorn

from agentweft.adapters.checkpoint import CHECKPOINT_SCHEMA, prepare_checkpoints
from agentweft.adapters.observability import HealthGauges, configure_export, configure_logging
from agentweft.contracts import Mode
from agentweft.kernel.errors import ConfigurationError
from agentweft.kernel.executor import Executor
from agentweft.kernel.publication import load_instances, publish
from agentweft.kernel.services import Platform, assemble
from agentweft.kernel.upkeep import background, repeat, upkeep
from agentweft.kernel.worker import Worker
from agentweft.server.app import create_app
from agentweft.storage.control import ControlStore, read_health
from agentweft.storage.database import Database
from agentweft.storage.migrate import migrate

# 框架日志。以命令方式运行时本模块名为 `__main__`，不能用来取得日志。
_log = logging.getLogger("agentweft")
# 接口进程退出时至少等待请求完成的秒数。
_MIN_DRAIN_S = 20
# 短请求到达时限之后，返回错误并写完日志所需的秒数。
_SETTLE_S = 5
# 健康快照的采集周期，单位秒。
_HEALTH_S = 15.0
# 删除一批数据的时限，单位秒。首次清理大量历史时明显慢于普通访问。
_PRUNE_S = 60.0


def load_platform(reference: str) -> Platform:
    """导入平台对象。

    Args:
        reference: 形如 `模块:对象名` 的引用。

    Returns:
        平台对象。

    Raises:
        ConfigurationError: 无法导入，或对象类型不符。
    """
    module, _, name = reference.partition(":")
    try:
        platform = getattr(importlib.import_module(module), name or "platform")
    except (ImportError, AttributeError) as error:
        raise ConfigurationError([f"无法导入平台对象 {reference}: {error}"]) from error
    if not isinstance(platform, Platform):
        raise ConfigurationError([f"{reference} 是 {type(platform).__name__}，不是 Platform 对象"])
    return platform


def dsn() -> str:
    """读取数据库连接串。

    Returns:
        连接串。

    Raises:
        ConfigurationError: 没有配置。
    """
    value = os.environ.get("AGENTWEFT_DSN")
    if not value:
        raise ConfigurationError(["缺少环境变量 AGENTWEFT_DSN"])
    return value


def observe(options: argparse.Namespace) -> Callable[[], None]:
    """为常驻进程配置日志、链路与指标。

    Args:
        options: 命令行选项。

    Returns:
        进程退出前调用的函数。
    """
    platform = load_platform(options.platform)
    configure_logging(platform.secrets, os.environ.get("AGENTWEFT_LOG_LEVEL", "INFO"))
    return configure_export(f"agentweft-{options.command}", platform.catalog.version)


def drain_s(platform: Platform) -> int:
    """得出接口进程退出时等待请求完成的时间，使正在执行的短请求都能得到结果。

    Args:
        platform: 平台对象。

    Returns:
        秒数。部署平台的终止宽限期必须更长。
    """
    limits = [
        application.budget.wall_s
        for application in platform.catalog.applications.values()
        if application.mode is Mode.INLINE
    ]
    return max(_MIN_DRAIN_S, math.ceil(max(limits, default=0) + _SETTLE_S))


class _Server(uvicorn.Server):
    """收到停止信号时先通知事件订阅结束。它们可能持续数小时，等不到自行结束。

    Attributes:
        stopping: 停止信号到达时设置。
    """

    def __init__(self, config: uvicorn.Config, stopping: threading.Event) -> None:
        """绑定停止标记。

        Args:
            config: 服务配置。
            stopping: 停止标记。
        """
        super().__init__(config)
        self.stopping = stopping

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        """处理停止信号。

        Args:
            sig: 信号。
            frame: 被中断的位置。
        """
        self.stopping.set()
        super().handle_exit(sig, frame)


def run_api(options: argparse.Namespace) -> None:
    """运行接口进程。

    Args:
        options: 命令行选项。
    """
    shutdown = observe(options)
    platform = load_platform(options.platform)
    app = create_app(platform, dsn())
    drain = drain_s(platform) if options.drain is None else options.drain
    _log.info("停止时最多等待请求 %d 秒，部署平台的终止宽限期应再长 10 秒以上", drain)
    network = socket.create_server((options.host, options.port), backlog=2048)
    listeners = [network, *([_unix_listener(options.uds)] if options.uds else [])]
    # uvicorn 停止服务后会重新发出收到的信号。默认的处理方式直接结束进程，下面的 finally 不会执行。
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        config = uvicorn.Config(app, log_config=None, timeout_graceful_shutdown=drain)
        _Server(config, app.state.backend.stopping).run(sockets=listeners)
    finally:
        shutdown()


def _unix_listener(path: Path) -> socket.socket:
    """监听一个只有本人可以访问的 Unix 套接字。

    Args:
        path: 套接字路径，必须尚不存在。

    Returns:
        已绑定的套接字。
    """
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(path))
    path.chmod(0o600)
    return listener


async def run_worker(options: argparse.Namespace) -> None:
    """运行长任务执行者。

    Args:
        options: 命令行选项。
    """
    platform = load_platform(options.platform)
    database = Database(dsn(), max_connections=options.slots + 5)
    checkpoints = Database(dsn(), max_connections=options.slots, search_path=CHECKPOINT_SCHEMA)
    services = assemble(platform, database, checkpoints)
    worker = Worker(services, _process_name(), slots=options.slots, lease_s=options.lease)
    await database.open()
    await checkpoints.open()
    try:
        async with upkeep(services):
            _on_terminate(lambda: worker.stop(options.drain))
            await worker.run()
    finally:
        await checkpoints.close()
        await database.close()


async def run_executor(options: argparse.Namespace) -> None:
    """运行写动作执行器，并采集运行健康快照。

    Args:
        options: 命令行选项。
    """
    platform = load_platform(options.platform)
    database = Database(dsn(), max_connections=options.slots * 2 + 5)
    services = assemble(platform, database)
    executor = Executor(services, _process_name(), platform.environment, slots=options.slots)
    await database.open()
    watching = repeat("采集健康指标", partial(update_health, database, HealthGauges()), _HEALTH_S)
    try:
        async with upkeep(services), background(watching):
            _on_terminate(executor.stop)
            await executor.run()
    finally:
        await database.close()


async def update_health(database: Database, gauges: HealthGauges) -> None:
    """更新健康指标。读取失败时清空，继续上报旧值会让监控误以为一切正常。

    Args:
        database: 已打开的数据库。
        gauges: 要更新的指标。
    """
    try:
        gauges.latest = await read_health(database)
    except Exception:
        gauges.latest = {}
        raise


async def run_migrate(options: argparse.Namespace) -> None:
    """执行数据库迁移，使用数据库所有者账号。

    Args:
        options: 命令行选项，未使用。
    """
    applied = await asyncio.to_thread(migrate, dsn())
    await prepare_checkpoints(dsn())
    print("\n".join(applied) or "没有新的迁移")


async def run_check(options: argparse.Namespace) -> None:
    """核对实例文件，不访问数据库。用于合并前检查。

    Args:
        options: 命令行选项。
    """
    entries = load_instances(load_platform(options.platform).catalog, options.instances)
    print(f"{len(entries)} 个应用实例的绑定完整")


async def run_publish(options: argparse.Namespace) -> None:
    """登记发布版本、连接器与应用实例，使用控制面账号。

    Args:
        options: 命令行选项。
    """
    platform = load_platform(options.platform)
    entries = load_instances(platform.catalog, options.instances)
    database = Database(dsn(), max_connections=1)
    await database.open()
    try:
        await publish(platform.catalog, ControlStore(database), entries)
    finally:
        await database.close()
    print(f"已发布版本 {platform.catalog.version}，{len(entries)} 个应用实例")


async def run_switch(options: argparse.Namespace) -> None:
    """停用或恢复一项能力，使用控制面账号。

    写动作立即停止提交，其余能力在各进程的配置刷新周期内生效。

    Args:
        options: 命令行选项。
    """
    disabled = options.command == "disable"
    database = Database(dsn(), max_connections=1)
    await database.open()
    try:
        await ControlStore(database).switch(
            *(options.tenant, options.kind, options.name),
            disabled=disabled,
            by=options.by if disabled else "",
            reason=options.reason if disabled else "",
        )
    finally:
        await database.close()
    print(f"已{'停用' if disabled else '恢复'} {options.tenant} 的 {options.kind} {options.name}")


async def run_prune(options: argparse.Namespace) -> None:
    """删除超过保留期限的数据，使用控制面账号。适合由定时任务每天执行。

    Args:
        options: 命令行选项。

    Raises:
        ConfigurationError: 保留天数小于 1，会删除刚刚结束的任务。
    """
    if options.days < 1:
        raise ConfigurationError(["--days 必须大于 0"])
    database = Database(dsn(), max_connections=1, response_s=_PRUNE_S)
    await database.open()
    try:
        pruned = await ControlStore(database).prune(options.kind, options.days)
    finally:
        await database.close()
    print(f"已删除 {pruned} 个任务或会话的 {options.kind} 数据，保留最近 {options.days} 天")


async def run_health(options: argparse.Namespace) -> None:
    """打印运行健康快照。

    Args:
        options: 命令行选项，未使用。
    """
    database = Database(dsn(), max_connections=1)
    await database.open()
    try:
        print(json.dumps(await read_health(database), ensure_ascii=False, indent=2))
    finally:
        await database.close()


def _process_name() -> str:
    """得出进程名称，用于排障。

    Returns:
        主机名与进程号。
    """
    return f"{socket.gethostname()}:{os.getpid()}"


def _on_terminate(stop: Callable[[], None]) -> None:
    """收到终止信号时调用指定函数。

    Args:
        stop: 停止函数。
    """
    loop = asyncio.get_running_loop()
    for number in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(number, stop)


def _parser() -> argparse.ArgumentParser:
    """定义命令行。

    Returns:
        解析器。
    """
    parser = argparse.ArgumentParser(prog="agentweft", description="AgentWeft 命令行")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("migrate", "执行数据库迁移"), ("health", "打印运行健康快照")):
        commands.add_parser(name, help=text)
    for name, text in (
        ("api", "运行接口进程"),
        ("worker", "运行长任务执行者"),
        ("executor", "运行写动作执行器"),
        ("check", "核对实例文件"),
        ("publish", "登记发布版本与应用实例"),
    ):
        commands.add_parser(name, help=text).add_argument("platform", help="模块:平台对象")
    api = commands.choices["api"]
    api.add_argument("--host", default="127.0.0.1", help="监听地址")
    api.add_argument("--port", type=int, default=8080, help="监听端口")
    api.add_argument("--uds", type=Path, default=None, help="同时监听 Unix 套接字")
    api.add_argument(
        "--drain", type=int, help="退出时等待请求完成的秒数，默认略长于短请求的最长时限"
    )
    commands.choices["worker"].add_argument("--slots", type=int, default=20, help="同时执行数")
    commands.choices["worker"].add_argument(
        "--drain", type=float, default=30.0, help="退出时等待任务完成的秒数"
    )
    commands.choices["worker"].add_argument(
        "--lease", type=float, default=30.0, help="租约秒数，进程异常退出后经过这么久由其他进程接手"
    )
    commands.choices["executor"].add_argument("--slots", type=int, default=10, help="同时处理数")
    for name in ("check", "publish"):
        commands.choices[name].add_argument("instances", type=Path, help="实例文件")
    for name, text in (("disable", "停用一项能力"), ("enable", "恢复一项能力")):
        switch = commands.add_parser(name, help=text)
        switch.add_argument("tenant", help="租户编号")
        switch.add_argument("kind", choices=("tool", "operation", "skill", "model"), help="类型")
        switch.add_argument("name", help="能力名称，写动作填写带版本的名称")
    prune = commands.add_parser("prune", help="删除超过保留期限的数据")
    prune.add_argument("kind", choices=("runs", "checkpoints", "sessions"), help="数据种类")
    prune.add_argument("--days", type=int, required=True, help="保留最近多少天")
    commands.choices["disable"].add_argument("--by", required=True, help="操作人")
    commands.choices["disable"].add_argument("--reason", required=True, help="原因")
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    """执行命令。

    Args:
        arguments: 命令行参数，供平台项目包装自己的启动命令；None 表示读取进程的参数。

    Returns:
        退出码。
    """
    options = _parser().parse_args(arguments)
    # 以 `agentweft` 命令启动时，当前目录不在导入路径中。
    sys.path.insert(0, str(Path.cwd()))
    handlers: dict[str, Callable[[argparse.Namespace], Coroutine[Any, Any, None]]] = {
        "worker": run_worker,
        "executor": run_executor,
        "migrate": run_migrate,
        "check": run_check,
        "publish": run_publish,
        "disable": run_switch,
        "enable": run_switch,
        "prune": run_prune,
        "health": run_health,
    }
    try:
        if options.command == "api":
            run_api(options)
        elif options.command in ("worker", "executor"):
            shutdown = observe(options)
            try:
                asyncio.run(handlers[options.command](options))
            finally:
                shutdown()
        else:
            asyncio.run(handlers[options.command](options))
    except ConfigurationError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
