"""长任务中图的执行：从检查点继续，把中断登记为等待条件，再把回答交还给图。"""

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.channels.delta import DeltaChannel
from langgraph.pregel import Pregel
from langgraph.types import Command, Interrupt, StateSnapshot
from pydantic import JsonValue, TypeAdapter
from pydantic_core import PydanticSerializationError

from agentweft.adapters.checkpoint import COPIED_FROM, FencedCheckpointSaver
from agentweft.kernel.errors import MisuseError, Parked
from agentweft.kernel.scope import RunScope, Tenure

# 框架等待函数在中断内容中使用的键，用来与图中的标准中断区分。
WAIT = "agentweft.wait"
# 把中断内容转换成 JSON。
_ANY: TypeAdapter[Any] = TypeAdapter(Any)

# 任何已编译的图，包括用函数式接口定义的。
type AnyGraph = Pregel[Any, Any, Any, Any]
# 接收流式输出：子图路径、输出类型与内容，含义与 LangGraph 的 `stream_mode` 相同。
type OnStream = Callable[[tuple[str, ...], str, Any], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class Interrupts:
    """怎样处理图中的标准中断。

    Attributes:
        decide: 由服务端直接回答一次中断，返回 None 表示交给用户。用于按规则自动批准。
        schema: 给出回答的 JSON Schema，用户提交时据此校验。中断自带 `response_schema` 时不使用。
    """

    decide: Callable[[Any], Any] = lambda _: None
    schema: Callable[[Any], Mapping[str, JsonValue]] = lambda _: {}


@dataclass(frozen=True, slots=True, kw_only=True)
class Invocation:
    """一次图的执行。

    Attributes:
        graph: 已编译的图。
        config: 运行配置。
        options: 传给 LangGraph 的其他参数。
        on_stream: 接收流式输出；None 表示不需要。
        interrupts: 怎样处理标准中断。
        continues: 接着哪个任务继续；None 表示从头开始。
    """

    graph: AnyGraph
    config: RunnableConfig
    options: Mapping[str, Any]
    on_stream: OnStream | None = None
    interrupts: Interrupts = field(default_factory=Interrupts)
    continues: UUID | None = None

    async def run(self, entry: Any) -> Any:
        """执行到结束、中断或断点为止。

        Args:
            entry: 初始状态、恢复命令，或 None 表示从检查点继续。

        Returns:
            图的输出。
        """
        if self.on_stream is None:
            return await self.graph.ainvoke(entry, self.config, **self.options)
        options = dict(self.options)
        asked = options.pop("stream_mode", "updates")
        modes: set[Any] = {asked} if isinstance(asked, str) else set(asked)
        final: Any = None
        options["stream_mode"] = [*(modes | {"values"})]
        pieces: AsyncIterator[Any] = self.graph.astream(entry, self.config, **options)
        async for piece in pieces:
            path, mode, data = piece if options.get("subgraphs") else ((), piece[0], piece[1])
            if mode == "values" and not path:
                final = data
            if mode in modes:
                await self.on_stream(path, mode, data)
        return final


async def execute_durably(scope: RunScope, tenure: Tenure, call: Invocation, state: Any) -> Any:
    """启动或恢复长任务的图。

    Args:
        scope: 运行接口的实现。
        tenure: 执行权。
        call: 图与参数。
        state: 初始状态，只在首次执行时使用。

    Returns:
        图的最终状态。

    Raises:
        Parked: 图需要等待。
        MisuseError: 重复启动，或图没有使用当前任务的检查点。
    """
    if tenure.flow_started:
        raise MisuseError("一个长任务只能执行一个流程，请把两个流程合并")
    tenure.flow_started = True
    saver, lease = call.graph.checkpointer, tenure.lease
    owner = (lease.target_id, lease.epoch)
    if not isinstance(saver, FencedCheckpointSaver) or (saver.run_id, saver.epoch) != owner:
        raise MisuseError("请为每次执行创建图，并传入 checkpointer=checkpoints(run)")
    snapshot = await call.graph.aget_state(call.config)
    entry: Any = state
    if snapshot.created_at is None:
        if call.continues:
            await _adopt(call.graph, saver, call.continues)
    elif COPIED_FROM not in (snapshot.metadata or {}):
        if not snapshot.next:
            return snapshot.values
        answers = await scope.services.runs.answers(lease)
        if await _at_breakpoint(call, snapshot) and _breakpoint_id(snapshot) not in answers:
            raise Parked([_breakpoint(snapshot)])
        entry = _entry(snapshot.interrupts, answers)
    while True:
        await call.run(entry)
        snapshot = await call.graph.aget_state(call.config)
        decided = _decided(snapshot.interrupts, call.interrupts)
        if not decided:
            break
        entry = Command(resume=decided)
    if snapshot.interrupts:
        raise Parked([_wait_item(item, call.interrupts) for item in snapshot.interrupts])
    if snapshot.next:
        raise Parked([_breakpoint(snapshot)])
    return snapshot.values


async def _adopt(graph: AnyGraph, saver: FencedCheckpointSaver, source: UUID) -> None:
    """把另一个任务的最终状态复制到当前任务，包括会跨执行保存状态的子图。

    Args:
        graph: 产生该状态的图。
        saver: 当前任务的检查点。
        source: 另一个任务。
    """
    parts: list[tuple[str, AnyGraph]] = [
        (path, cast(AnyGraph, part)) for path, part in graph.get_subgraphs(recurse=True)
    ]
    # 主图放在最后：中途崩溃时主图还没有状态，恢复后会全部重新复制。
    for path, part in [*parts, ("", graph)]:
        location = {"thread_id": str(source), "checkpoint_ns": path}
        saved = await saver.aget_tuple({"configurable": location})
        if saved is None:
            continue
        # 增量通道在检查点中只有变化的部分，需要由图还原出完整内容。
        growing = [name for name, item in part.channels.items() if isinstance(item, DeltaChannel)]
        values: Mapping[str, Any] = {}
        if growing:
            values = (await graph.aget_state({"configurable": location})).values
        await saver.adopt(saved, path, {name: values[name] for name in growing if name in values})


def _entry(waiting: Sequence[Interrupt], answers: Mapping[str, JsonValue]) -> Command[Any] | None:
    """由已收到的回答得出恢复命令。

    Args:
        waiting: 当前的中断。
        answers: 中断编号与回答。

    Returns:
        恢复命令；没有新的回答时为 None，未完成的节点会重跑并重新进入等待。
    """
    resume = {
        # 等待函数的恢复值需要包装，空值才能与“没有回答”区分。
        item.id: {"value": answers[item.id]} if _is_wait(item) else answers[item.id]
        for item in waiting
        if item.id in answers
    }
    return Command(resume=resume) if resume else None


def _decided(waiting: Sequence[Interrupt], interrupts: Interrupts) -> dict[str, Any]:
    """取得可以由服务端直接回答的中断。

    Args:
        waiting: 当前的中断。
        interrupts: 处理方式。

    Returns:
        中断编号与回答。
    """
    decided = {item.id: interrupts.decide(item.value) for item in waiting if not _is_wait(item)}
    return {name: answer for name, answer in decided.items() if answer is not None}


def _is_wait(item: Interrupt) -> bool:
    """判断中断是否来自框架的等待函数。

    Args:
        item: 中断。

    Returns:
        是否来自等待函数。
    """
    return isinstance(item.value, dict) and WAIT in item.value


def _wait_item(item: Interrupt, interrupts: Interrupts) -> dict[str, JsonValue]:
    """把 LangGraph 的中断转换成数据库中的等待条件。

    Args:
        item: 中断。
        interrupts: 处理方式。

    Returns:
        等待条件，编号使用中断编号。标准中断的内容放在 `detail.request` 中，由客户端展示。

    Raises:
        MisuseError: 中断的内容不能转换成 JSON。
    """
    value = item.value
    if _is_wait(item):
        wait = value[WAIT]
        return {
            "wait_id": item.id,
            "kind": wait["kind"],
            "action_id": wait.get("action_id"),
            "due_at": wait.get("due_at"),
            "detail": {key: wait[key] for key in ("prompt", "schema", "role") if key in wait},
        }
    try:
        request: JsonValue = _ANY.dump_python(value, mode="json", by_alias=True)
    except PydanticSerializationError as error:
        raise MisuseError("interrupt 的内容必须能转换成 JSON，用户才能看到") from error
    prompt = request.get("description", "") if isinstance(request, dict) else str(request)
    schema = item.response_schema or interrupts.schema(value)
    detail = {"prompt": prompt, "schema": schema, "request": request}
    return {"wait_id": item.id, "kind": "input", "detail": cast(JsonValue, detail)}


async def _at_breakpoint(call: Invocation, snapshot: StateSnapshot) -> bool:
    """判断检查点是否停在静态断点。进程可能在到达断点之后、登记等待之前崩溃，不能因此越过断点。

    Args:
        call: 图与参数。
        snapshot: 当前检查点。

    Returns:
        是否停在 `interrupt_before` 之前，或 `interrupt_after` 之后。
    """
    before, after = (
        call.options.get(name) or getattr(call.graph, f"{name}_nodes")
        for name in ("interrupt_before", "interrupt_after")
    )
    if snapshot.interrupts:
        return False
    if before and (before == "*" or set(before) & set(snapshot.next)):
        return True
    if not after or snapshot.parent_config is None:
        return False
    finished = (await call.graph.aget_state(snapshot.parent_config)).next
    return after == "*" or bool(set(after) & set(finished))


def _breakpoint_id(snapshot: StateSnapshot) -> str:
    """生成断点的等待编号。

    Args:
        snapshot: 停在断点的检查点。

    Returns:
        编号，每个检查点不同。
    """
    return f"breakpoint-{snapshot.config['configurable']['checkpoint_id']}"


def _breakpoint(snapshot: StateSnapshot) -> dict[str, JsonValue]:
    """把静态断点转换成等待条件，提交任意内容后继续。

    Args:
        snapshot: 停在断点的检查点。

    Returns:
        等待条件。
    """
    detail: dict[str, JsonValue] = {
        "prompt": "流程停在断点，确认后继续",
        "schema": {},
        "request": {"next": list(snapshot.next)},
    }
    return {"wait_id": _breakpoint_id(snapshot), "kind": "input", "detail": detail}
