"""执行业务入口并归一错误。短请求与长任务共用。"""

import asyncio
from collections.abc import Awaitable, Iterator
from typing import cast

from opentelemetry import trace
from pydantic import BaseModel

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from agentweft.kernel.scope import RunScope
from agentweft.kernel.telemetry import log_failure
from agentweft.kernel.tools import timed_out
from agentweft.storage.errors import LeaseLostError


async def execute(scope: RunScope, data: BaseModel) -> BaseModel:
    """在剩余时间内执行业务入口。

    Args:
        scope: 运行接口。
        data: 已校验的输入。

    Returns:
        业务结果，已确认是声明的输出类型。

    Raises:
        AgentWeftError: 业务失败、超时或返回类型不符。
        LeaseLostError: 执行权已失效。
        Parked: 流程需要等待。
    """
    application, span = scope.caller.instance.application, trace.get_current_span()
    span.set_attributes(scope.caller.content(input=data))
    try:
        async with asyncio.timeout(scope.caller.meter.remaining_s()):
            result: object = await _ungrouped(application.handler(scope, data))
    except AgentWeftError, LeaseLostError:
        raise
    except TimeoutError as error:
        raise timed_out(scope.caller.meter, f"应用 {application.name}") from error
    except asyncio.CancelledError as error:
        task = asyncio.current_task()
        if task is None or task.cancelling():
            raise
        # 没有人要求中止，是业务代码等待了一个已被它取消的子任务。
        message = "应用等待了已取消的子任务，没有处理 CancelledError"
        raise AgentWeftError(ErrorCode.INTERNAL, message, phase=Phase.RESULT) from error
    except Exception as error:
        log_failure(f"应用 {application.name}", error)
        message = f"应用执行失败: {type(error).__name__}，详情见日志"
        raise AgentWeftError(ErrorCode.INTERNAL, message, phase=Phase.RESULT) from error
    if not isinstance(result, application.output):
        message = (
            f"应用 {application.name} 返回了 {type(result).__name__}，"
            f"声明的输出是 {application.output.__name__}"
        )
        raise AgentWeftError(ErrorCode.INTERNAL, message, phase=Phase.RESULT)
    span.set_attributes(scope.caller.content(output=result))
    # 上面已按声明的输出模型核对过类型。
    return cast(BaseModel, result)


async def _ungrouped[T](work: Awaitable[T]) -> T:
    """业务代码可能在任务组中执行流程，此时 Python 会把异常包装成异常组，这里取出真正的原因。

    Args:
        work: 业务入口。

    Returns:
        业务结果。

    Raises:
        BaseException: 组中的第一个错误；没有错误时是“需要等待”。
    """
    try:
        return await work
    except BaseExceptionGroup as group:
        causes = list(_causes(group))
        raise next((item for item in causes if isinstance(item, Exception)), causes[0]) from group


def _causes(group: BaseExceptionGroup[BaseException]) -> Iterator[BaseException]:
    """展开异常组。

    Args:
        group: 异常组，可能嵌套。

    Yields:
        其中的每个异常。
    """
    for item in group.exceptions:
        if isinstance(item, BaseExceptionGroup):
            yield from _causes(item)
        else:
            yield item
