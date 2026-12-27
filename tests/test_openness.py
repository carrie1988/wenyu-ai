"""封装不减少 LangGraph 的能力：标准中断、运行上下文、流式、断点、函数式接口与接着旧任务继续。"""

import asyncio
import itertools
import operator
import uuid
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.runnables import RunnableConfig
from langgraph.channels.delta import DeltaChannel
from langgraph.func import entrypoint
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import interrupt
from pydantic import BaseModel

from agentweft.adapters.langgraph import (
    FlowContext,
    checkpoints,
    run_flow,
    run_graph,
    wait_for_input,
)
from agentweft.adapters.resuming import Interrupts
from agentweft.contracts import Mode, Run
from agentweft.testing import Stack
from tests.small import Dsn, Text, application, running


class State(TypedDict, total=False):
    """测试图的状态。

    Attributes:
        text: 最后写入的文字。
        steps: 走过的步骤。
    """

    text: str
    steps: Annotated[list[str], operator.add]


def _chain(**nodes: Callable[..., Any]) -> StateGraph[Any, Any]:
    """按先后顺序连接节点。

    Args:
        nodes: 节点名与函数。

    Returns:
        尚未编译的图。
    """
    graph = StateGraph(State)
    names = [START, *nodes, END]
    for name, node in nodes.items():
        graph.add_node(name, node)
    for before, after in itertools.pairwise(names):
        graph.add_edge(before, after)
    return graph


def _finished(
    dsn: Dsn, handler: Any, *answers: Any, text: str = ""
) -> tuple[dict[str, Any], list[Any]]:
    """执行一个任务，依次回答它的等待项。

    Args:
        dsn: 由角色得出连接串。
        handler: 业务入口。
        answers: 依次给出的回答。
        text: 输入。

    Returns:
        已结束的任务，以及每次等待时展示给用户的内容。
    """

    async def scenario() -> tuple[dict[str, Any], list[Any]]:
        """启动任务，逐个回答。"""
        shown: list[Any] = []
        async with running(dsn, application("open", handler)) as stack:
            run_id = await stack.start("alice", "open", {"text": text})
            for answer in answers:
                run = await stack.wait("alice", run_id, "waiting", "failed")
                for wait in run["waits"]:
                    shown.append(wait["detail"])
                    assert await _answer(stack, run_id, wait, answer) == 204
            return await stack.wait("alice", run_id, "succeeded", "failed"), shown

    return asyncio.run(scenario())


async def _answer(stack: Stack, run_id: str, wait: Any, value: Any, user: str = "alice") -> int:
    """提交一个回答。

    Args:
        stack: 框架进程。
        run_id: 任务编号。
        wait: 等待项。
        value: 回答。
        user: 提交人。

    Returns:
        状态码。
    """
    async with stack.client(user) as client:
        path = f"/v1/runs/{run_id}/inputs/{wait['wait_id']}"
        return (await client.post(path, json={"value": value})).status_code


@pytest.mark.parametrize("answer", ["可以", {"decisions": [{"type": "approve"}]}, None, 0])
def test_plain_interrupt_accepts_any_answer(dsn: Dsn, answer: Any) -> None:
    """没有声明格式的标准中断可以使用，回答原样交给节点；内容恰好像框架的等待条件也不会混淆。"""

    def ask(state: State) -> State:
        """用标准中断提问。"""
        return {"text": repr(interrupt({"kind": "input", "question": "继续吗"}))}

    async def handler(run: Run, data: Text) -> Text:
        """执行第三方风格的图。"""
        graph = _chain(ask=ask).compile(checkpointer=checkpoints(run))
        return Text(text=(await run_graph(run, graph, {}, max_steps=5))["text"])

    run, shown = _finished(dsn, handler, answer)
    assert run["output"] == {"text": repr(answer)}
    assert shown[0]["request"] == {"kind": "input", "question": "继续吗"}


def test_interrupts_can_be_decided_or_checked_by_the_application(dsn: Dsn) -> None:
    """应用可以自动回答一部分中断，并为其余中断规定格式；只有发起人能回答，格式不符被拒绝。"""

    def first(state: State) -> State:
        """连续提问两次。"""
        return {"steps": [interrupt("安全"), interrupt("危险")]}

    def second(state: State) -> State:
        """再提问一次，由应用自动回答。"""
        return {"steps": [interrupt("安全")]}

    policy = Interrupts(
        decide=lambda value: "自动" if value == "安全" else None,
        schema=lambda value: {"enum": ["批准", "拒绝"]},
    )

    async def handler(run: Run, data: Text) -> Text:
        """执行图。"""
        graph = _chain(first=first, second=second).compile(checkpointer=checkpoints(run))
        final = await run_graph(run, graph, {}, max_steps=9, interrupts=policy)
        return Text(text=",".join(final["steps"]))

    async def scenario() -> None:
        """先用错误的身份与格式回答，再正确回答。"""
        async with running(dsn, application("open", handler)) as stack:
            run_id = await stack.start("alice", "open", {})
            (wait,) = (await stack.wait("alice", run_id, "waiting"))["waits"]
            assert wait["detail"]["request"] == "危险"
            assert await _answer(stack, run_id, wait, "批准", user="bob") == 404
            assert await _answer(stack, run_id, wait, "随便") == 422
            assert await _answer(stack, run_id, wait, "批准") == 204
            assert (await stack.wait("alice", run_id))["output"] == {"text": "自动,批准,自动"}

    asyncio.run(scenario())


def test_context_store_callbacks_and_streaming_reach_the_graph(dsn: Dsn) -> None:
    """自定义上下文、存储、回调、标签与子图的流式输出都能使用，`thread_id` 始终是任务编号。"""
    seen: dict[str, Any] = {"pieces": [], "chains": 0}

    class Counting(AsyncCallbackHandler):
        """统计回调次数。"""

        async def on_chain_start(self, *args: Any, **kwargs: Any) -> None:
            """记录一次。"""
            seen["chains"] += 1
            seen["tags"] = kwargs["tags"]

    # 流程状态。
    class Whole(BaseModel):
        # 文字。
        text: str = ""

    class Who(TypedDict):
        """自定义的运行上下文。"""

        # 用户。
        who: str

    async def inner(state: State, runtime: Runtime[Who]) -> State:
        """读取上下文与存储，并输出自定义内容。"""
        assert runtime.store is not None
        await runtime.store.aput(("notes",), "a", {"text": "记住"})
        runtime.stream_writer("进度")
        return {"text": runtime.context["who"]}

    async def outer(state: Whole, config: RunnableConfig) -> dict[str, str]:
        """记录线程编号。"""
        seen["thread"] = config["configurable"]["thread_id"]
        return {}

    async def handler(run: Run, data: Text) -> Text:
        """执行带有子图的流程。"""

        async def keep(path: tuple[str, ...], mode: str, piece: Any) -> None:
            """记录流式输出。"""
            seen["pieces"].append((len(path), mode, piece))

        store = InMemoryStore()
        flow = StateGraph(Whole)
        flow.add_node("child", _chain(inner=inner).compile())
        flow.add_node("outer", outer)
        flow.add_edge(START, "child")
        flow.add_edge("child", "outer")
        flow.add_edge("outer", END)
        final = await run_flow(
            run,
            flow,
            Whole(),
            compiling={"store": store},
            context={"who": "自定义"},
            config={
                "callbacks": [Counting()],
                "tags": ["业务标签"],
                "configurable": {"thread_id": "别的任务"},
            },
            on_stream=keep,
            stream_mode=["custom", "updates"],
            subgraphs=True,
        )
        assert (await store.aget(("notes",), "a")) is not None
        assert seen["thread"] == str(run.run_id)
        return Text(text=final.text)

    run, _ = _finished(dsn, handler)
    assert run["output"] == {"text": "自定义"}
    assert (1, "custom", "进度") in seen["pieces"]
    assert {mode for _, mode, _ in seen["pieces"]} == {"custom", "updates"}
    assert seen["chains"] > 0 and "业务标签" in seen["tags"]


@pytest.mark.parametrize(
    ("option", "stops"), [({"interrupt_before": ["b"]}, 1), ({"interrupt_after": "*"}, 3)]
)
def test_breakpoints_wait_for_the_user(dsn: Dsn, option: dict[str, Any], stops: int) -> None:
    """静态断点处等待用户确认，确认后继续，每个节点只执行一次。"""
    names = ("a", "b", "c")

    async def handler(run: Run, data: Text) -> Text:
        """带断点执行。"""
        nodes = {name: lambda state, name=name: {"steps": [name]} for name in names}
        graph = _chain(**nodes).compile(checkpointer=checkpoints(run))
        final = await run_graph(run, graph, {}, max_steps=9, **option)
        return Text(text="".join(final["steps"]))

    # 最后一个节点之后已经结束，不再停下。
    run, shown = _finished(dsn, handler, *[None] * min(stops, 2))
    assert run["output"] == {"text": "abc"}
    assert shown[0]["request"] == {"next": ["b"]}


def test_crash_at_a_breakpoint_does_not_skip_it(dsn: Dsn, monkeypatch: pytest.MonkeyPatch) -> None:
    """到达断点之后、登记等待之前崩溃，恢复后仍然停在断点。"""
    from agentweft.adapters import resuming

    real, crashes = resuming._breakpoint, iter([True])

    def crash_once(snapshot: Any) -> Any:
        """第一次登记等待时失败，任务随后重试。"""
        if next(crashes, False):
            raise ConnectionError("模拟崩溃")
        return real(snapshot)

    monkeypatch.setattr(resuming, "_breakpoint", crash_once)
    entered: list[str] = []

    async def handler(run: Run, data: Text) -> Text:
        """带断点执行。"""

        def work(state: State) -> State:
            """记录执行。"""
            entered.append("b")
            return {}

        graph = _chain(a=lambda state: {"steps": ["a"]}, b=work)
        try:
            await run_graph(
                run,
                graph.compile(checkpointer=checkpoints(run)),
                {},
                max_steps=9,
                interrupt_before=["b"],
            )
        except ConnectionError as error:
            raise _retryable() from error
        return data

    async def scenario() -> None:
        """等待任务停下，确认节点没有执行。"""
        async with running(dsn, application("open", handler)) as stack:
            run_id = await stack.start("alice", "open", {})
            (wait,) = (await stack.wait("alice", run_id, "waiting"))["waits"]
            assert entered == []
            await _answer(stack, run_id, wait, None)
            assert (await stack.wait("alice", run_id))["state"] == "succeeded"
            assert entered == ["b"]

    asyncio.run(scenario())


def _retryable() -> Exception:
    """生成一个可重试的错误。

    Returns:
        框架错误。
    """
    from agentweft.contracts import AgentWeftError, ErrorCode, Phase

    return AgentWeftError(
        ErrorCode.UPSTREAM_UNAVAILABLE, "稍后重试", phase=Phase.UPSTREAM, retryable=True
    )


def test_functional_api_can_wait_and_resume(dsn: Dsn) -> None:
    """用函数式接口编写的流程同样可以等待与恢复。"""

    async def handler(run: Run, data: Text) -> Text:
        """执行函数式流程。"""

        @entrypoint(checkpointer=checkpoints(run) or None)
        async def flow(text: str) -> str:
            """先后使用标准中断与框架的等待函数。"""
            plain = interrupt("第一问")
            typed = wait_for_input(run, "第二问", Text)
            return f"{text}{plain}{typed.text}"

        return Text(text=await run_graph(run, flow, data.text, max_steps=5))

    async def scenario() -> None:
        """依次回答。"""
        async with running(dsn, application("open", handler)) as stack:
            run_id = await stack.start("alice", "open", {"text": "甲"})
            (wait,) = (await stack.wait("alice", run_id, "waiting"))["waits"]
            assert await _answer(stack, run_id, wait, "乙") == 204
            while wait["detail"]["prompt"] != "第二问":
                (wait,) = (await stack.wait("alice", run_id, "waiting"))["waits"]
            assert await _answer(stack, run_id, wait, {"text": "丙"}) == 204
            assert (await stack.wait("alice", run_id))["output"] == {"text": "甲乙丙"}

    asyncio.run(scenario())


def _extend(value: list[str], writes: Any) -> list[str]:
    """合并增量通道的写入。

    Args:
        value: 当前内容。
        writes: 新的写入。

    Returns:
        合并后的内容。
    """
    return [*value, *(item for write in writes for item in write)]


class Memory(TypedDict, total=False):
    """跨任务延续的状态。

    Attributes:
        log: 只保存变化部分的列表。
        hidden: 不在输入中出现的内部状态。
    """

    log: Annotated[list[str], DeltaChannel(_extend, snapshot_frequency=50)]
    hidden: int


class Visits(TypedDict, total=False):
    """子图自己的状态，不与父图共用。

    Attributes:
        trail: 历次执行的记录，只保存变化部分。
        log: 交给父图的日志。
    """

    trail: Annotated[list[str], DeltaChannel(_extend, snapshot_frequency=50)]
    log: list[str]


def _remembering(run: Run) -> Any:
    """创建会记住内容的图，其中的子图也保存自己的状态。

    Args:
        run: 运行接口。

    Returns:
        已编译的图。
    """

    def count(state: Memory) -> Memory:
        """累计执行次数，并写入日志。"""
        hidden = state.get("hidden", 0) + 1
        return {"hidden": hidden, "log": [f"第{hidden}次"]}

    def inner(state: Visits) -> Visits:
        """按自己的记录统计执行次数。"""
        return {"trail": ["来过"], "log": [f"子图{len(state.get('trail', [])) + 1}"]}

    child = StateGraph(Visits)
    child.add_node("inner", inner)
    child.add_edge(START, "inner")
    graph = StateGraph(Memory)
    graph.add_node("count", count)
    graph.add_node("child", child.compile(checkpointer=True))
    graph.add_edge(START, "count")
    graph.add_edge("count", "child")
    return graph.compile(checkpointer=checkpoints(run))


def _continuing(before: Callable[[Run], Awaitable[None]] | None = None) -> Any:
    """生成接着旧任务继续的业务入口，输入为旧任务编号，空表示从头开始。

    Args:
        before: 执行图之前的准备。

    Returns:
        业务入口。
    """

    async def handler(run: Run, data: Text) -> Text:
        """执行会记住内容的图。"""
        if before:
            await before(run)
        final = await run_graph(
            run,
            _remembering(run),
            {"log": ["输入"]},
            max_steps=9,
            continues=uuid.UUID(data.text) if data.text else None,
        )
        return Text(text=f"{final['hidden']}|{','.join(final['log'])}")

    return handler


def test_continuing_keeps_the_whole_state_and_branches_stay_apart(dsn: Dsn) -> None:
    """接着旧任务继续时保留全部状态，包括内部状态与子图的状态；两个分支与原任务互不影响。"""

    async def scenario() -> None:
        """执行一次，再从它分出两个分支，最后从分支继续。"""
        async with running(dsn, application("open", _continuing())) as stack:

            async def once(user: str, source: str) -> tuple[str, Any]:
                """执行一轮并返回编号与结果。"""
                run_id = await stack.start(user, "open", {"text": source})
                run = await stack.wait(user, run_id, "succeeded", "failed")
                return run_id, run["output"] or run["error"]["code"]

            first, output = await once("alice", "")
            assert output == {"text": "1|输入,第1次,子图1"}
            _, left = await once("alice", first)
            branch, right = await once("alice", first)
            assert left == right == {"text": "2|输入,第1次,子图1,输入,第2次,子图2"}
            _, deeper = await once("alice", branch)
            assert deeper["text"] == f"3|{right['text'][2:]},输入,第3次,子图3"
            assert (await once("bob", first))[1] == "not_found"
            assert (await once("alice", str(uuid.uuid4())))[1] == "not_found"

    asyncio.run(scenario())


def test_crash_after_copying_still_applies_the_new_input(
    dsn: Dsn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """复制完旧状态后崩溃，恢复后继续写入新的输入，而不是把旧结果当成新结果。"""
    from agentweft.adapters.resuming import Invocation

    real, crashes = Invocation.run, iter([False, True])

    async def crash_second(self: Invocation, entry: Any) -> Any:
        """第二个任务第一次执行时失败，此时旧状态已经复制。"""
        if next(crashes, False):
            raise _retryable()
        return await real(self, entry)

    monkeypatch.setattr(Invocation, "run", crash_second)

    async def scenario() -> None:
        """执行一次，再接着它继续。"""
        async with running(dsn, application("open", _continuing())) as stack:
            first = await stack.start("alice", "open", {})
            await stack.wait("alice", first)
            second = await stack.start("alice", "open", {"text": first})
            output = (await stack.wait("alice", second))["output"]["text"]
            assert output == "2|输入,第1次,子图1,输入,第2次,子图2"

    asyncio.run(scenario())


def test_short_request_explains_that_it_cannot_wait(dsn: Dsn) -> None:
    """短请求中的图发生中断时返回明确的错误，不会把半成品当作结果。"""

    async def handler(run: Run, data: Text) -> Text:
        """在短请求中提问。"""
        graph = _chain(ask=lambda state: {"text": interrupt("继续吗")}).compile()
        return Text(text=(await run_graph(run, graph, {}, max_steps=5))["text"])

    async def scenario() -> None:
        """调用短请求。"""
        async with (
            running(dsn, application("open", handler, Mode.INLINE)) as stack,
            stack.client("alice") as client,
        ):
            reply = await client.post("/v1/apps/open/invoke", json={"input": {}})
            assert "长任务" in reply.json()["error"]["message"], reply.text

    asyncio.run(scenario())


def test_streaming_works_in_short_requests(dsn: Dsn) -> None:
    """短请求也能接收流式输出，并得到最终状态。"""
    seen: list[str] = []

    async def handler(run: Run, data: Text) -> Text:
        """流式执行。"""

        async def keep(path: tuple[str, ...], mode: str, piece: Any) -> None:
            """记录输出类型。"""
            seen.append(mode)

        graph = StateGraph(State, FlowContext)
        graph.add_node("only", lambda state: {"text": "完成"})
        graph.add_edge(START, "only")
        final = await run_graph(run, graph.compile(), {}, max_steps=5, on_stream=keep)
        return Text(text=final["text"])

    async def scenario() -> None:
        """调用短请求。"""
        async with (
            running(dsn, application("open", handler, Mode.INLINE)) as stack,
            stack.client("alice") as client,
        ):
            reply = await client.post("/v1/apps/open/invoke", json={"input": {}})
            assert reply.json()["output"] == {"text": "完成"}, reply.text

    asyncio.run(scenario())
    assert seen == ["updates"]
