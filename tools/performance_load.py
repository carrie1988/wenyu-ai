"""性能门禁的负载：在一个进程内运行完整框架，输出每项操作的平均耗时。

只使用对外接口，因此可以测量框架的任意版本。由 tools.performance_gate 启动。
用法: python -m tools.performance_load '{"durable": {"api": "连接串", ...}, "fast": {...}}'
durable 的每次提交都写到磁盘，能发现提交次数变多；fast 不等待写盘，能发现往返与计算变多。
"""

import asyncio
import json
import statistics
import sys
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agentweft.adapters.langgraph import FlowContext, run_flow
from agentweft.contracts import (
    Application,
    Budget,
    CallContext,
    EventKind,
    Message,
    Mode,
    ModelRole,
    Run,
    Tool,
)
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.services import Platform
from agentweft.testing import Bench, ScriptedModel, Stack, Users

# 流程的节点数。
STEPS = 10
# 每个任务写入的事件批数，以及每批的事件数。达到该数量时框架立即写入一批。
BATCHES, BATCH_SIZE = 20, 50
# 唯一的用户。
USERS = Users({"u": {"use"}})


# 全部负载共用的输入与输出。
class Item(BaseModel):
    # 编号。
    n: int = 0


# 内存中的工具，不访问网络。
ADD = Tool(name="load.add.v1", permission="use", input=Item, output=Item, timeout_s=5)
# 使用固定回复的模型。
WRITER = ModelRole(name="writer", max_output_tokens=10)


class Adder:
    """工具实现。"""

    async def __call__(self, ctx: CallContext, data: Item) -> Item:
        """返回加一的结果。

        Args:
            ctx: 调用上下文。
            data: 输入。

        Returns:
            输出。
        """
        return Item(n=data.n + 1)


async def answer(run: Run, data: Item) -> Item:
    """短请求：一次工具调用与一次模型调用。

    Args:
        run: 运行接口。
        data: 输入。

    Returns:
        模型给出的结果。
    """
    found = await run.call(ADD, data)
    return await run.generate(WRITER, [Message("user", str(found.n))], Item)


async def nothing(run: Run, data: Item) -> Item:
    """没有任何工作的长任务。

    Args:
        run: 运行接口。
        data: 输入。

    Returns:
        输入。
    """
    return data


async def report(run: Run, data: Item) -> Item:
    """连续写入事件的长任务。

    Args:
        run: 运行接口。
        data: 输入。

    Returns:
        输入。
    """
    for number in range(BATCHES * BATCH_SIZE):
        await run.publish(EventKind.PROGRESS, {"n": number})
    return data


async def tick(state: Item) -> dict[str, int]:
    """流程中的一步。

    Args:
        state: 流程状态。

    Returns:
        加一后的状态。
    """
    return {"n": state.n + 1}


async def walk(run: Run, data: Item) -> Item:
    """由多个节点组成的流程，每一步都写入检查点。

    Args:
        run: 运行接口。
        data: 输入。

    Returns:
        最终状态。
    """
    flow = StateGraph(Item, FlowContext)
    names = [f"step{number}" for number in range(STEPS)]
    for name in names:
        flow.add_node(name, tick)
    for left, right in zip([START, *names], [*names, END], strict=True):
        flow.add_edge(left, right)
    return await run_flow(run, flow, data)


def _platform() -> tuple[Platform, list[InstanceEntry]]:
    """装配平台，每个负载对应一个同名实例。

    Returns:
        平台与实例。
    """
    catalog, entries = Catalog("1"), []
    handlers = {"answer": answer, "nothing": nothing, "report": report, "walk": walk}
    for name, handler in handlers.items():
        inline = handler is answer
        catalog.add(
            Application(
                name=name,
                permission="use",
                input=Item,
                output=Item,
                handler=handler,
                mode=Mode.INLINE if inline else Mode.DURABLE,
                budget=Budget(wall_s=60, tool_calls=10, model_tokens=1_000),
                tools=(ADD,) if inline else (),
                models=(WRITER,) if inline else (),
            )
        )
        config = {"models": {"writer": {"client": "fixed", "model": "m"}}} if inline else {}
        entries.append(
            InstanceEntry(
                tenant="local",
                id=name,
                application=name,
                config=config,
                max_running=100,
                max_queued=10_000,
            )
        )
    catalog.tool(ADD, Adder())
    catalog.model("fixed", ScriptedModel(always='{"n": 1}'))
    return Platform(catalog=catalog, identity=USERS, access=USERS), entries


async def _short(platform: Platform, entries: list[InstanceEntry], count: int) -> float:
    """依次执行短请求，不使用数据库。

    Args:
        platform: 平台。
        entries: 实例。
        count: 次数。

    Returns:
        单次平均耗时，单位毫秒。
    """
    bench, user = await Bench.create(platform, entries), USERS.principal("u")
    begin = time.perf_counter()
    for number in range(count):
        await bench.invoke("answer", {"n": number}, user)
    return (time.perf_counter() - begin) * 1000 / count


async def _finished(stack: Stack, name: str) -> tuple[datetime, datetime]:
    """执行一个长任务。

    Args:
        stack: 框架进程。
        name: 负载名称。

    Returns:
        数据库记录的受理时刻与结束时刻，不含查询结果的等待时间。
    """
    run = await stack.wait("u", await stack.start("u", name, {"n": 0}), timeout_s=60)
    if run["state"] != "succeeded":
        raise RuntimeError(f"{name} 没有成功: {run['error']}")
    return datetime.fromisoformat(run["created_at"]), datetime.fromisoformat(run["finished_at"])


async def _together(stack: Stack, name: str, count: int) -> float:
    """同时提交一批长任务。

    Args:
        stack: 框架进程。
        name: 负载名称。
        count: 任务数。

    Returns:
        从第一个受理到最后一个结束，平均每个任务的耗时，单位毫秒。
    """
    times = await asyncio.gather(*[_finished(stack, name) for _ in range(count)])
    elapsed = max(end for _, end in times) - min(begin for begin, _ in times)
    return elapsed.total_seconds() * 1000 / count


async def _alone(stack: Stack, count: int) -> float:
    """逐个执行没有工作的长任务。

    Args:
        stack: 框架进程。
        count: 任务数。

    Returns:
        从受理到结束的中位耗时，单位毫秒。
    """
    times = [await _finished(stack, "nothing") for _ in range(count)]
    return statistics.median((end - begin).total_seconds() * 1000 for begin, end in times)


@asynccontextmanager
async def _warm(dsn: Mapping[str, str]) -> AsyncIterator[Stack]:
    """启动框架进程，先建立连接并完成首次编译，使它们不计入结果。

    Args:
        dsn: 由框架角色到连接串。

    Yields:
        框架进程。
    """
    async with Stack.running(*_platform(), dsn.__getitem__) as stack:
        await asyncio.gather(*[_finished(stack, name) for name in ("nothing", "walk") * 10])
        yield stack


async def measure(databases: Mapping[str, Mapping[str, str]]) -> dict[str, float]:
    """执行全部负载。

    Args:
        databases: `durable` 与 `fast` 两个数据库，各为框架角色到连接串。

    Returns:
        指标名称到耗时，单位毫秒，越小越好。
    """
    await _short(*_platform(), 200)
    results = {"短请求": await _short(*_platform(), 3_000)}
    async with _warm(databases["durable"]) as stack:
        results["写盘：单个长任务"] = await _alone(stack, 40)
        results["写盘：长任务，200 个同时"] = await _together(stack, "nothing", 200)
        results["写盘：流程的一步，40 个流程同时"] = await _together(stack, "walk", 40) / STEPS
        results["写盘：一批事件，16 个任务同时"] = await _together(stack, "report", 16) / BATCHES
    async with _warm(databases["fast"]) as stack:
        results["不等写盘：长任务，600 个同时"] = await _together(stack, "nothing", 600)
        results["不等写盘：流程的一步，100 个流程同时"] = (
            await _together(stack, "walk", 100) / STEPS
        )
    return results


def main(argument: Any) -> None:
    """测量并输出一行 JSON。

    Args:
        argument: 两个数据库的连接串，JSON 格式。
    """
    print(json.dumps(asyncio.run(measure(json.loads(argument))), ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
