"""用 dcode（`deepagents-code`）编写编程 Agent。`create_cli_agent` 的参数与能力全部可用。

`DEEPAGENTS_HOME` 决定用户记忆、Skill 与配置的位置，dcode 在导入时读取，必须在启动进程前设置。
"""

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from deepagents.backends.composite import CompositeBackend
from deepagents_code import agent as upstream_agent
from deepagents_code._cli_context import CLIContextSchema
from deepagents_code.approval_mode import (
    APPROVAL_MODE_NAMESPACE,
    ApprovalMode,
    approval_mode_key,
    approval_mode_payload,
)
from deepagents_code.auto_mode import USER_PROMPT_METADATA_KEY, user_prompt_metadata
from deepagents_code.skills.trust import SKILL_TRUST_INTERRUPT_TYPE
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore
from pydantic import JsonValue

from agentweft.adapters.conversation import KernelTools, converse, turn_id
from agentweft.adapters.dcode_hosting import (
    Hosting,
    Workplace,
    control_stacks,
    current_hosting,
    hosted,
)
from agentweft.adapters.governed import control_of
from agentweft.adapters.langgraph import checkpoints
from agentweft.adapters.resuming import AnyGraph, Interrupts
from agentweft.contracts import Run
from agentweft.kernel.errors import MisuseError

# 不允许执行命令时提供的文件工具。
_WITHOUT_SHELL = ("ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep")
# 一段文字。
_TEXT: dict[str, JsonValue] = {"type": "string"}
# 每种审批决定除 `type` 之外必须提供的内容。
_DECISIONS: Mapping[str, dict[str, JsonValue]] = {
    "approve": {},
    "reject": {},
    "respond": {"message": _TEXT},
    "edit": {
        "edited_action": {
            "type": "object",
            "properties": {"name": _TEXT, "args": {"type": "object"}},
            "required": ["name", "args"],
        }
    },
}


@asynccontextmanager
async def dcode_agent(
    run: Run,
    model: BaseChatModel,
    assistant_id: str = "agent",
    *,
    workplace: Workplace | None = None,
    middleware: Sequence[AgentMiddleware[Any, Any, Any]] = (),
    **building: Any,
) -> AsyncIterator[tuple[AnyGraph, CompositeBackend]]:
    """为一次执行创建 dcode Agent。离开时恢复原状，因此应在其中完成对话。

    主 Agent 与子 Agent 的模型调用、工具调用都计入本次执行的预算与用量，包括按名称选择的其他模型。

    Args:
        run: 运行接口，必须是长任务。
        model: 用 `kernel_model` 创建的模型。
        assistant_id: 用户记忆与 Skill 在 `DEEPAGENTS_HOME` 中的目录名，不同用户应使用不同的名称。
        workplace: 执行环境；None 表示直接在本机执行，只适合单人使用。
        middleware: 加在主 Agent 与每个子 Agent 上的中间件，靠近模型与工具，在 dcode 自带的之后。
        building: `create_cli_agent` 的其他参数。`model_retries` 默认为 0，因为框架已经负责重试。

    Yields:
        与 `create_cli_agent` 相同的返回值：Agent 与文件工具使用的执行环境。
    """
    hosting = Hosting(
        replace(control_of(model), harness=None, narrated=False),
        workplace,
        (*middleware, KernelTools(run)),
        str(building.get("cwd") or Path.cwd()),
    )
    options: dict[str, Any] = {
        "checkpointer": checkpoints(run),
        "store": InMemoryStore(),
        "model_retries": 0,
        **building,
    }
    if workplace and not options.get("enable_shell", True):
        options.setdefault("fs_tools", list(_WITHOUT_SHELL))
    with hosted(hosting):
        control_stacks(model)
        # 创建时要读取记忆、Skill 与子 Agent 的配置文件，因此放到线程中。
        yield await asyncio.to_thread(
            upstream_agent.create_cli_agent, model, assistant_id, **options
        )


async def converse_with_dcode(
    run: Run,
    agent: AnyGraph,
    request: str | HumanMessage,
    *,
    mode: ApprovalMode = ApprovalMode.MANUAL,
    context: CLIContextSchema | None = None,
    **running: Any,
) -> Mapping[str, Any]:
    """与 dcode Agent 对话一轮，用法与 `converse` 相同。

    Args:
        run: 运行接口。
        agent: `dcode_agent` 创建的 Agent。
        request: 用户本轮的要求。
        mode: 审批方式：`MANUAL` 逐项询问用户；`AUTO` 由分类器审查，创建时还要传入
            `auto_mode_enabled=True`；`YOLO` 全部自动执行。
        context: dcode 的运行参数，例如改用的模型；审批与编号由框架填写。
        running: 传给 `converse` 的其他参数。省略 `interrupts` 时，用 `answer_schema` 校验回答。

    Returns:
        最终状态。

    Raises:
        MisuseError: 不在 `dcode_agent` 的范围内，或 Agent 没有 `store`，无法记录审批方式。
    """
    if agent.store is None:
        raise MisuseError("dcode 需要 store 才能读取审批方式")
    thread, turn = str(run.run_id), turn_id(run)
    key = approval_mode_key(thread)
    await agent.store.aput(APPROVAL_MODE_NAMESPACE, key, dict(approval_mode_payload(mode=mode)))
    message = HumanMessage(request) if isinstance(request, str) else request
    # 分类器只采信这里记录的用户原话，不采信对话中的其他内容。
    trusted = {USER_PROMPT_METADATA_KEY: user_prompt_metadata(message.text, [], turn_id=turn)}
    message = message.model_copy(
        update={"additional_kwargs": {**trusted, **message.additional_kwargs}}
    )
    given = context or CLIContextSchema()
    chosen = replace(
        given,
        workspace={"cwd": current_hosting().cwd, **given.workspace},
        approval_mode=mode.value,
        auto_approve=mode is not ApprovalMode.MANUAL,
        approval_mode_key=key,
        thread_id=thread,
        turn_id=turn,
    )
    options = {"interrupts": Interrupts(schema=answer_schema), **running}
    return await converse(run, agent, message, context=chosen, **options)


def answer_schema(request: Any) -> dict[str, JsonValue]:
    """给出 dcode 的审批与提问要求的回答格式，在用户提交时校验。

    Args:
        request: 中断的内容。

    Returns:
        JSON Schema；其他中断为空，不校验。
    """
    kind = request if isinstance(request, Mapping) else {}
    if "action_requests" in kind:
        reviews = [_decision(item["allowed_decisions"]) for item in kind["review_configs"]]
        decisions = _exactly(len(kind["action_requests"]), {"prefixItems": [*reviews]})
        return _object({"decisions": decisions})
    if kind.get("type") == "ask_user":
        answers = _object({"answers": _exactly(len(kind["questions"]), {"items": _TEXT})})
        cancelled = _object({"status": {"const": "cancelled"}})
        return {"anyOf": [answers, cancelled]}
    if kind.get("type") == SKILL_TRUST_INTERRUPT_TYPE:
        return _object({"approved": {"type": "boolean"}})
    return {}


def _decision(allowed: Sequence[str]) -> JsonValue:
    """生成一项审批决定的格式。

    Args:
        allowed: 允许的决定。

    Returns:
        JSON Schema。
    """
    return {"anyOf": [_object({"type": {"const": name}, **_DECISIONS[name]}) for name in allowed]}


def _object(fields: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """生成对象的格式，列出的字段都必须提供。

    Args:
        fields: 字段。

    Returns:
        JSON Schema。
    """
    return {"type": "object", "properties": dict(fields), "required": [*fields]}


def _exactly(count: int, items: Mapping[str, JsonValue]) -> JsonValue:
    """生成固定长度的数组的格式。

    Args:
        count: 长度。
        items: 对元素的要求。

    Returns:
        JSON Schema。
    """
    return {"type": "array", "minItems": count, "maxItems": count, **items}
