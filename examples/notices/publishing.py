"""长任务示例：撰写公告、由发起人确认、提交写动作、等待审批与执行结果。

每个节点都可能在恢复时重跑，因此节点内只做可以重复的事：只读调用、按业务键去重的提案、等待。
"""

from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from agentweft.adapters.langgraph import FlowContext, run_flow, wait_for_action, wait_for_input
from agentweft.contracts import (
    ActionState,
    ActionTicket,
    Application,
    Budget,
    EventKind,
    Message,
    Mode,
    Run,
)
from examples.notices.contracts import PUBLISH, WRITER, Notice


# 发布任务的输入。
class Topic(BaseModel):
    # 公告主题。
    text: str = Field(min_length=1, max_length=200)
    # 发布前是否由发起人确认草稿。
    confirm: bool = False


# 发起人对草稿的确认。
class Confirmation(BaseModel):
    # 是否继续发布。
    proceed: bool


# 发布任务的结果。
class PublishResult(BaseModel):
    # `published` 表示已经发布，其余表示没有发布的原因。
    outcome: Literal["published", "declined", "not_executed"]
    # 下游记录编号；没有发布时为 None。
    record_id: str | None = None


# 流程状态。
class State(BaseModel):
    # 任务输入。
    topic: Topic
    # 草稿。
    draft: Notice | None = None
    # 提案凭证。
    ticket: ActionTicket | None = None
    # 结果。
    result: PublishResult | None = None


async def compose(state: State, runtime: Runtime[FlowContext]) -> dict[str, Notice]:
    """撰写草稿。

    Args:
        state: 流程状态。
        runtime: 流程上下文。

    Returns:
        草稿。
    """
    run = runtime.context.run
    await run.publish(EventKind.PROGRESS, {"stage": "撰写草稿"})
    messages = [Message("system", "撰写一份简短公告。"), Message("user", state.topic.text)]
    return {"draft": await run.generate(WRITER, messages, Notice)}


async def confirm(state: State, runtime: Runtime[FlowContext]) -> dict[str, PublishResult]:
    """需要时等待发起人确认草稿。

    Args:
        state: 流程状态。
        runtime: 流程上下文。

    Returns:
        发起人放弃时直接给出结果，否则没有变化。
    """
    if state.topic.confirm and state.draft:
        prompt = f"是否发布《{state.draft.title}》？"
        if not wait_for_input(runtime.context.run, prompt, Confirmation).proceed:
            return {"result": PublishResult(outcome="declined")}
    return {}


async def propose(state: State, runtime: Runtime[FlowContext]) -> dict[str, ActionTicket]:
    """提交发布意图。

    Args:
        state: 流程状态。
        runtime: 流程上下文。

    Returns:
        提案凭证。
    """
    assert state.draft is not None  # noqa: S101 由流程顺序保证
    return {"ticket": await runtime.context.run.propose(PUBLISH, state.draft)}


async def settle(state: State, runtime: Runtime[FlowContext]) -> dict[str, PublishResult]:
    """等待审批与执行，取得回执。

    Args:
        state: 流程状态。
        runtime: 流程上下文。

    Returns:
        发布结果。
    """
    assert state.ticket is not None  # noqa: S101 由流程顺序保证
    run = runtime.context.run
    if wait_for_action(run, state.ticket) is not ActionState.SUCCEEDED:
        return {"result": PublishResult(outcome="not_executed")}
    receipt = await run.receipt(PUBLISH, state.ticket)
    return {"result": PublishResult(outcome="published", record_id=receipt.record_id)}


def build_flow() -> StateGraph[State, FlowContext]:
    """连接各个节点。

    Returns:
        尚未编译的流程。
    """
    flow = StateGraph(State, FlowContext)
    for name, node in (
        ("compose", compose),
        ("confirm", confirm),
        ("propose", propose),
        ("settle", settle),
    ):
        flow.add_node(name, node)
    flow.add_edge(START, "compose")
    flow.add_edge("compose", "confirm")
    flow.add_conditional_edges("confirm", lambda state: END if state.result else "propose")
    flow.add_edge("propose", "settle")
    flow.add_edge("settle", END)
    return flow


# 发布流程。构造一次，供全部任务使用。
FLOW = build_flow()


async def publish_notice(run: Run, topic: Topic) -> PublishResult:
    """执行发布流程。

    Args:
        run: 运行接口。
        topic: 主题。

    Returns:
        发布结果。
    """
    final = await run_flow(run, FLOW, State(topic=topic))
    assert final.result is not None  # noqa: S101 每条路径都会写入结果
    return final.result


# 公告发布。
PUBLISHING = Application(
    name="notice.publishing",
    permission="notice.use",
    input=Topic,
    output=PublishResult,
    handler=publish_notice,
    mode=Mode.DURABLE,
    budget=Budget(wall_s=300, tool_calls=10, model_tokens=20_000),
    actions=(PUBLISH,),
    models=(WRITER,),
)
