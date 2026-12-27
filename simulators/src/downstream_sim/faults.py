"""写接口的故障注入。用来验证“请求可能已生效，但调用方不知道”这类情况。"""

import asyncio
from collections.abc import Callable, Coroutine
from enum import StrEnum
from typing import Any

from fastapi import HTTPException


# 可注入的故障。
class Fault(StrEnum):
    # 正常处理。
    NONE = "none"
    # 明确拒绝，没有生效。
    REJECT = "reject"
    # 服务繁忙，没有生效。
    BUSY = "busy"
    # 已经生效，但返回网关超时。
    LOST_RESPONSE = "lost_response"
    # 先返回网关超时，延迟一段时间后才生效。
    LATE_COMMIT = "late_commit"
    # 已经生效，但返回内容不符合契约。
    INVALID_BODY = "invalid_body"
    # 没有生效，却返回网关超时。
    DROPPED = "dropped"


class FaultPlan:
    """按顺序使用的故障安排，用完后恢复正常。

    Attributes:
        queue: 尚未使用的故障。
    """

    def __init__(self) -> None:
        """没有安排任何故障。"""
        self.queue: list[Fault] = []

    def next(self) -> Fault:
        """取出下一次写入使用的故障。

        Returns:
            故障；没有安排时为正常。
        """
        return self.queue.pop(0) if self.queue else Fault.NONE


# 延迟生效的等待时间，单位秒。对账逻辑必须等待超过它，才能判定没有生效。
LATE_COMMIT_DELAY_S = 0.5

# 尚未完成的延迟生效任务，保留引用以防被垃圾回收。
_pending: set[asyncio.Task[None]] = set()


async def commit_with_fault(
    fault: Fault, commit: Callable[[], Coroutine[Any, Any, dict[str, Any]]]
) -> dict[str, Any]:
    """按指定故障执行一次写入。

    Args:
        fault: 要注入的故障。
        commit: 真正产生业务效果的操作。

    Returns:
        正常或内容异常时的响应正文。

    Raises:
        HTTPException: 拒绝、繁忙或网关超时。
    """
    if fault is Fault.REJECT:
        raise HTTPException(422, "业务规则不允许")
    if fault is Fault.BUSY:
        raise HTTPException(503, "服务繁忙", headers={"Retry-After": "1"})
    if fault is Fault.DROPPED:
        raise HTTPException(504, "网关超时")
    if fault is Fault.LATE_COMMIT:
        task = asyncio.create_task(_commit_later(commit))
        _pending.add(task)
        task.add_done_callback(_pending.discard)
        raise HTTPException(504, "网关超时")
    receipt = await commit()
    if fault is Fault.LOST_RESPONSE:
        raise HTTPException(504, "网关超时")
    if fault is Fault.INVALID_BODY:
        return {"message": "ok"}
    return receipt


async def _commit_later(commit: Callable[[], Coroutine[Any, Any, dict[str, Any]]]) -> None:
    """延迟后再产生业务效果。

    Args:
        commit: 真正产生业务效果的操作。
    """
    await asyncio.sleep(LATE_COMMIT_DELAY_S)
    await commit()
