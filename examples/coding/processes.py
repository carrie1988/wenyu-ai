"""启动外部进程：限制时间与输出，结束时连同它的后代一起清理。"""

import asyncio
import contextlib
import os
import signal
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

# 解释命令文本的 shell。管道中任何一段失败，整条命令都算失败，否则 `测试 | tail` 会掩盖失败。
SHELL = ("/bin/bash", "-o", "pipefail", "-c")
# 默认保留的输出字节数。
_OUTPUT_LIMIT = 2 * 1024 * 1024
# 进程结束后等待剩余输出的时间，单位秒。脱离进程组的后代可能一直占住输出，因此不能无限等待。
_DRAIN_S = 2.0
# 反复结束进程组的最长时间，单位秒。
_KILL_S = 2.0
# 两次结束进程组之间的间隔，单位秒。
_KILL_INTERVAL_S = 0.01


@dataclass(frozen=True, slots=True)
class Completed:
    """进程的结果。

    Attributes:
        output: 标准输出，可能包含标准错误。
        exit_code: 退出码；被信号结束时为负数，超时为 None。
        truncated: 输出是否超过上限而被截断。
    """

    output: bytes
    exit_code: int | None
    truncated: bool


async def run_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    stdin: bytes = b"",
    output_limit: int = _OUTPUT_LIMIT,
    keep_stderr: bool = True,
) -> Completed:
    """执行一个进程并等待结束。超时或取消时强制结束整个进程组。

    Args:
        argv: 程序与参数，不经过命令解释器。
        cwd: 工作目录。
        env: 完整的环境变量，不继承当前进程的环境。
        timeout_s: 时限，单位秒。
        stdin: 写入标准输入的内容。
        output_limit: 最多保留的输出字节数，超出部分丢弃。
        keep_stderr: 是否把标准错误并入输出。

    Returns:
        进程的结果。
    """
    loop = asyncio.get_running_loop()
    transport, capture = await loop.subprocess_exec(
        lambda: _Capture(output_limit),
        *argv,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.PIPE if stdin else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT if keep_stderr else asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    timed_out = False
    try:
        if isinstance(feed := transport.get_pipe_transport(0), asyncio.WriteTransport):
            feed.write(stdin)
            feed.close()
        async with asyncio.timeout(timeout_s):
            await capture.exited.wait()
    except TimeoutError:
        timed_out = True
    finally:
        # 进程正常退出后也要清理它启动的后台进程。
        await _kill_group(transport.get_pid())
        await capture.exited.wait()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(capture.drained.wait(), _DRAIN_S)
        transport.close()
    return Completed(
        output=bytes(capture.output[:output_limit]),
        exit_code=None if timed_out else transport.get_returncode(),
        truncated=len(capture.output) > output_limit,
    )


async def _kill_group(group: int) -> None:
    """结束整个进程组，直到其中没有进程。正在创建的子进程可能躲过一次信号，因此需要重复。

    Args:
        group: 进程组编号。
    """
    with contextlib.suppress(ProcessLookupError, TimeoutError):
        async with asyncio.timeout(_KILL_S):
            while True:
                # 只剩已退出而未回收的进程时，macOS 报告没有权限，稍后会变为不存在。
                with contextlib.suppress(PermissionError):
                    os.killpg(group, signal.SIGKILL)
                await asyncio.sleep(_KILL_INTERVAL_S)


class _Capture(asyncio.SubprocessProtocol):
    """收集进程的输出。

    不使用 `asyncio.create_subprocess_exec`：它要等输出管道关闭才认为进程结束，而后台进程会一直
    占住管道。

    Attributes:
        output: 已收到的输出，长度超过上限表示发生了截断。
        exited: 进程是否已经退出。
        drained: 输出是否已经读完。
    """

    def __init__(self, limit: int) -> None:
        """准备缓冲区。

        Args:
            limit: 最多保留的字节数。
        """
        self.output = bytearray()
        self.exited = asyncio.Event()
        self.drained = asyncio.Event()
        self._limit = limit

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        """保存输出，只保留到刚好超过上限为止。

        Args:
            fd: 管道编号，未使用。
            data: 新的输出。
        """
        self.output += data[: self._limit + 1 - len(self.output)]

    def process_exited(self) -> None:
        """记录进程已经退出。"""
        self.exited.set()

    def connection_lost(self, exc: Exception | None) -> None:
        """记录输出已经读完。

        Args:
            exc: 异常，未使用。
        """
        self.drained.set()
