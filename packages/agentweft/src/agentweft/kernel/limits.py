"""下游并发上限与单次执行预算。"""

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from agentweft.contracts import AgentWeftError, Budget, ErrorCode, Phase

# 达到并发上限后最多等待多久，超过则返回过载，单位秒。
_QUEUE_WAIT_S = 1.0


class Gates:
    """把全局并发上限平均分给各进程，因此不需要跨进程协调。

    Attributes:
        replicas: 会调用下游的进程总数上限，必须与自动扩容的上限一致。
    """

    def __init__(self, replicas: int) -> None:
        """创建并发控制。

        Args:
            replicas: 会调用下游的进程总数上限。
        """
        self.replicas = replicas
        self._gates: dict[str, asyncio.Semaphore] = {}

    @asynccontextmanager
    async def enter(self, name: str, limit: int | None) -> AsyncIterator[None]:
        """占用一个并发名额，退出时释放。

        Args:
            name: 下游名称。
            limit: 全部进程合计的上限；None 表示不限制。

        Yields:
            占用期间。

        Raises:
            AgentWeftError: 等待后仍没有名额。
        """
        if limit is None:
            yield
            return
        gate = self._gates.setdefault(name, asyncio.Semaphore(limit // self.replicas))
        try:
            await asyncio.wait_for(gate.acquire(), _QUEUE_WAIT_S)
        except TimeoutError:
            raise AgentWeftError(
                ErrorCode.OVERLOADED,
                f"{name} 的并发已达上限",
                phase=Phase.ADMISSION,
                retryable=True,
                retry_after_s=_QUEUE_WAIT_S,
            ) from None
        try:
            yield
        finally:
            gate.release()


class Meter:
    """单次执行的预算。长任务跨多次执行累计，等待期间不计时。

    Attributes:
        budget: 上限。
        tool_calls: 已用的工具与动作调用次数。
        input_tokens: 已用的模型输入令牌。
        output_tokens: 已用的模型输出令牌。
        unreported_calls: 模型服务没有报告用量的调用次数，大于 0 说明令牌数偏小。
    """

    def __init__(self, budget: Budget, carried: Mapping[str, Any] | None = None) -> None:
        """开始计时。

        Args:
            budget: 上限。
            carried: 之前执行已用的量，由 `export` 产生。
        """
        used = carried or {}
        self.budget = budget
        self.tool_calls = int(used.get("tool_calls", 0))
        self.input_tokens = int(used.get("input_tokens", 0))
        self.output_tokens = int(used.get("output_tokens", 0))
        self.unreported_calls = int(used.get("unreported_calls", 0))
        self._wall_before = float(used.get("wall_s", 0.0))
        self._started = time.monotonic()
        # 业务代码可能在多个线程中上报用量。
        self._counting = threading.Lock()

    def remaining_s(self) -> float:
        """计算剩余时间。

        Returns:
            剩余秒数，用完为 0。
        """
        used = self._wall_before + time.monotonic() - self._started
        return max(0.0, self.budget.wall_s - used)

    def count_call(self) -> None:
        """记录一次工具或动作调用。

        Raises:
            AgentWeftError: 次数已用完。
        """
        if self.tool_calls >= self.budget.tool_calls:
            raise _exhausted("工具调用次数")
        self.tool_calls += 1

    def return_call(self) -> None:
        """撤回一次记录。调用停下等待用户时使用，恢复后会重新执行并记录。"""
        self.tool_calls -= 1

    def require_tokens(self) -> None:
        """在调用模型前确认仍有令牌预算。

        Raises:
            AgentWeftError: 令牌已用完。
        """
        if self.input_tokens + self.output_tokens >= self.budget.model_tokens:
            raise _exhausted("模型令牌")

    def count_tokens(self, input_tokens: int | None, output_tokens: int | None) -> None:
        """累计一次模型调用的用量。

        Args:
            input_tokens: 输入令牌；没有报告为 None。
            output_tokens: 输出令牌；没有报告为 None。
        """
        with self._counting:
            self.input_tokens += input_tokens or 0
            self.output_tokens += output_tokens or 0
            self.unreported_calls += input_tokens is None or output_tokens is None

    def export(self) -> dict[str, float]:
        """导出累计用量，供下一次执行继续计算。

        Returns:
            各项用量。
        """
        return {
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "unreported_calls": self.unreported_calls,
            "wall_s": round(self.budget.wall_s - self.remaining_s(), 3),
        }


def _exhausted(what: str) -> AgentWeftError:
    """创建预算用尽错误。

    Args:
        what: 用尽的项目。

    Returns:
        错误对象。
    """
    return AgentWeftError(ErrorCode.BUDGET_EXHAUSTED, f"{what}预算已用完", phase=Phase.ADMISSION)
