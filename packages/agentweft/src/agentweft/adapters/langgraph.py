"""用 LangGraph 编写流程：启动、恢复、等待与节点观测。

业务代码直接使用 LangGraph 的 `StateGraph`，状态必须是 pydantic 模型。节点会在恢复时从头重跑，
因此节点内的操作必须可以重复：`call` 只读，`propose` 按业务键去重，等待函数按出现顺序取回结果。
"""

import copy
import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp, GraphRecursionError
from langgraph.graph import StateGraph
from langgraph.pregel.protocol import PregelProtocol
from langgraph.types import interrupt
from pydantic import BaseModel

from agentweft.adapters.checkpoint import FencedCheckpointSaver
from agentweft.adapters.resuming import (
    WAIT,
    AnyGraph,
    Interrupts,
    Invocation,
    OnStream,
    execute_durably,
)
from agentweft.contracts import (
    ActionState,
    ActionTicket,
    ActionWait,
    AgentWeftError,
    ErrorCode,
    InputWait,
    Phase,
    Run,
    TimerWait,
)
from agentweft.kernel.errors import MisuseError
from agentweft.kernel.scope import RunScope
from agentweft.kernel.telemetry import Telemetry

# 图因中断而停下时，LangGraph 在返回值中使用的键。
INTERRUPT = "__interrupt__"
# 单次执行最多经过的步数，防止流程中的循环无法结束。
DEFAULT_MAX_STEPS = 200


@dataclass(frozen=True, slots=True)
class FlowContext:
    """流程上下文，节点通过 `runtime.context` 取得。不写入检查点。

    Attributes:
        run: 运行接口。
    """

    run: Run


async def run_flow[S: BaseModel](
    run: Run,
    graph: StateGraph[S, Any],
    state: S,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    compiling: Mapping[str, Any] | None = None,
    **running: Any,
) -> S:
    """执行流程。长任务恢复时从检查点继续，此时忽略传入的初始状态。

    Args:
        run: 运行接口。
        graph: 尚未编译的流程。
        state: 初始状态。
        max_steps: 单次执行最多经过的步数。
        compiling: 传给 `graph.compile` 的参数，例如 `store`、`cache`。
        running: 传给 `run_graph` 的其他参数。

    Returns:
        最终状态。

    Raises:
        AgentWeftError: 节点失败或步数超限。
        Parked: 流程需要等待，由 Worker 处理，业务代码不得捕获。
        MisuseError: 同一任务启动了两个流程。
    """
    observed = _observed(graph, scope_of(run).services.telemetry)
    compiled = observed.compile(**{**(compiling or {}), "checkpointer": checkpoints(run)})
    values = await run_graph(run, compiled, state, max_steps=max_steps, **running)
    return type(state).model_validate(values)


def checkpoints(run: Run) -> FencedCheckpointSaver | Literal[False]:
    """取得当前任务的检查点，创建图时作为 `checkpointer` 传入。短请求没有检查点，得到 False。

    必须在创建时传入：LangGraph 在创建时登记状态中用到的类型，事后替换检查点会丢掉登记，
    恢复出的嵌套对象会变成字典。

    Args:
        run: 运行接口。

    Returns:
        只允许当前执行者写入的检查点，不能用于其他任务。

    Raises:
        RuntimeError: 进程没有配置检查点数据库。
    """
    scope = scope_of(run)
    if scope.tenure is None:
        return False
    if scope.services.checkpoints is None:
        raise RuntimeError("当前进程没有配置检查点数据库")
    tenure, database = scope.tenure, scope.services.checkpoints
    lease = tenure.lease
    return FencedCheckpointSaver(
        database, lease.tenant_id, lease.target_id, lease.epoch, tenure.forget_failures
    )


async def run_graph(
    run: Run,
    graph: AnyGraph,
    state: Any,
    *,
    max_steps: int,
    context: Any = None,
    config: RunnableConfig | None = None,
    continues: UUID | None = None,
    interrupts: Interrupts | None = None,
    on_stream: OnStream | None = None,
    **options: Any,
) -> Any:
    """执行一个已编译的 LangGraph 图，例如第三方库创建的 Agent。恢复与等待的规则同 `run_flow`。

    图中可以使用标准的 `interrupt`，任务会等待发起人回答；给出 `response_schema` 时按它校验回答。

    Args:
        run: 运行接口。
        graph: 为本次执行创建的图，创建时传入 `checkpointer=checkpoints(run)`。
        state: 初始状态。
        max_steps: 单次执行最多经过的步数。
        context: 图的运行上下文；None 表示 `FlowContext(run)`，节点通过 `runtime.context.run` 取得。
        config: LangGraph 运行配置，例如 `callbacks`、`tags` 与 `configurable`。其中的 `thread_id`
            固定为任务编号。
        continues: 接着自己的哪个任务继续，保留它的全部状态，`state` 作为新的输入。被取消的任务
            也可以继续。
        interrupts: 怎样处理标准中断；None 表示全部由任务发起人回答。
        on_stream: 接收流式输出，类型由 `stream_mode` 指定，默认为 `updates`。
        options: 传给 `ainvoke` 或 `astream` 的其他参数，例如 `interrupt_before` 与 `durability`。

    Returns:
        最终状态。

    Raises:
        AgentWeftError: 节点失败、步数超限，或要继续的任务不可用。
        Parked: 图需要等待，由 Worker 处理，业务代码不得捕获。
        MisuseError: 同一任务启动了两个流程。
    """
    scope = scope_of(run)
    configurable = dict((config or {}).get("configurable", {}))
    if scope.tenure:
        configurable["thread_id"] = str(scope.tenure.lease.target_id)
        options = {"durability": "sync"} | options
    call = Invocation(
        graph=graph,
        config={**(config or {}), "recursion_limit": max_steps, "configurable": configurable},
        options=options | {"context": FlowContext(run) if context is None else context},
        on_stream=on_stream,
        interrupts=interrupts or Interrupts(),
        continues=continues,
    )
    if continues:
        scope.require_tenure("接着其他任务继续")
        await _require_finished(scope, continues)
    try:
        if scope.tenure:
            return await execute_durably(scope, scope.tenure, call, state)
        values = await call.run(state)
    except GraphRecursionError:
        raise AgentWeftError(
            ErrorCode.BUDGET_EXHAUSTED, "流程步数超过上限", phase=Phase.RESULT
        ) from None
    if isinstance(values, Mapping) and INTERRUPT in values:
        scope.require_tenure("等待")
    return values


async def _require_finished(scope: RunScope, run_id: UUID) -> None:
    """确认可以接着一个任务继续。

    Args:
        scope: 运行接口的实现。
        run_id: 任务编号，必须由同一用户在同一应用实例中发起，并且已经结束。

    Raises:
        AgentWeftError: 任务不存在、属于他人，或还没有结束。
    """
    caller = scope.caller
    view = await scope.services.views.get(caller.principal.tenant_id, run_id)
    owner = (caller.principal.subject_id, caller.instance.instance_id)
    if view is None or (view.subject_id, view.instance_id) != owner:
        raise AgentWeftError(ErrorCode.NOT_FOUND, "没有找到要继续的任务", phase=Phase.ADMISSION)
    if view.finished_at is None:
        raise AgentWeftError(ErrorCode.CONFLICT, "要继续的任务还没有结束", phase=Phase.ADMISSION)


def wait_for_action(run: Run, ticket: ActionTicket) -> ActionState:
    """等待写动作到达终态，期间不占用 Worker。只能在流程节点中调用。

    Args:
        run: 运行接口。
        ticket: 提案凭证。

    Returns:
        终态。成功后用 `run.receipt` 读取回执。
    """
    answer = _wait(run, ActionWait(action_id=ticket.action_id))
    return ActionState(answer["state"])


def wait_until(run: Run, moment: datetime) -> None:
    """等待到指定时刻。节点重跑时以首次登记的时刻为准。

    Args:
        run: 运行接口。
        moment: 唤醒时刻，必须带时区。

    Raises:
        MisuseError: 时刻没有时区。
    """
    if moment.tzinfo is None:
        raise MisuseError("唤醒时刻必须带时区，例如 datetime.now(UTC)")
    _wait(run, TimerWait(due_at=moment))


def wait_for_input[M: BaseModel](
    run: Run, prompt: str, model: type[M], *, role: str | None = None
) -> M:
    """等待用户或审核人补充输入。

    Args:
        run: 运行接口。
        prompt: 展示给用户的问题。
        model: 期望的输入模型。
        role: 允许提交的角色；None 表示只能由任务发起人提交。

    Returns:
        已校验的输入。
    """
    wait = InputWait(prompt=prompt, schema=model.model_json_schema(), role=role)
    return model.model_validate(_wait(run, wait))


def _wait(run: Run, condition: BaseModel) -> Any:
    """登记等待条件并取得恢复值。

    Args:
        run: 运行接口。
        condition: 等待条件。

    Returns:
        恢复值。

    Raises:
        AgentWeftError: 当前是短请求。
        MisuseError: 不在流程节点中。
    """
    scope_of(run).require_tenure("等待")
    try:
        get_config()
    except RuntimeError:
        raise MisuseError("等待函数只能在流程节点中调用，请用 run_flow 执行流程") from None
    return interrupt({WAIT: condition.model_dump(mode="json", by_alias=True)})["value"]


def scope_of(run: Run) -> RunScope:
    """取得运行接口的实现。

    Args:
        run: 由内核注入的运行接口。

    Returns:
        实现对象。

    Raises:
        TypeError: 不是由内核创建。
    """
    if not isinstance(run, RunScope):
        raise TypeError("运行接口必须由内核创建")
    return run


class _ObservedNode(Runnable[Any, Any]):
    """为一个节点加上链路片段。

    Attributes:
        node_name: 节点名。
        inner: 原节点。
        telemetry: 观测入口。
    """

    def __init__(self, node_name: str, inner: Runnable[Any, Any], telemetry: Telemetry) -> None:
        """包装节点。

        Args:
            node_name: 节点名。
            inner: 原节点。
            telemetry: 观测入口。
        """
        self.node_name = node_name
        self.inner = inner
        self.telemetry = telemetry

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        """不支持同步执行。

        Args:
            input: 未使用。
            config: 未使用。
            kwargs: 未使用。

        Returns:
            不会返回。

        Raises:
            NotImplementedError: 始终抛出。
        """
        raise NotImplementedError("流程只支持异步执行")

    async def ainvoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        """执行原节点。

        Args:
            input: 节点输入。
            config: LangGraph 运行配置。
            kwargs: 其他参数。

        Returns:
            节点输出。

        Raises:
            GraphBubbleUp: 节点进入等待，属于正常流程，不标记为错误。
        """
        with self.telemetry.node(self.node_name) as span:
            try:
                return await self.inner.ainvoke(input, config, **kwargs)
            except GraphBubbleUp as signal:
                span.set_attribute("agentweft.waiting", True)
                paused = signal
        raise paused


def _observed(graph: StateGraph[Any, Any], telemetry: Telemetry) -> StateGraph[Any, Any]:
    """复制流程，并为每个节点加上链路片段。不修改原流程。

    Args:
        graph: 业务代码构造的流程。
        telemetry: 观测入口。

    Returns:
        可以编译的副本。
    """
    observed = copy.copy(graph)
    nodes: Mapping[str, Any] = graph.nodes
    observed.nodes = {
        name: spec
        if isinstance(spec.runnable, PregelProtocol)
        else dataclasses.replace(spec, runnable=_ObservedNode(name, spec.runnable, telemetry))
        for name, spec in nodes.items()
    }
    return observed
