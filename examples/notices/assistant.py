"""自主节点示例：Agent 自行查资料并提交公告。它只能提案，不能批准或执行。"""

from pydantic import BaseModel, Field

from agentweft.adapters.deepagents import AgentSpec, run_agent
from agentweft.contracts import Application, Budget, Mode, Run
from examples.notices.contracts import PUBLISH, SEARCH, WRITER


# 交给助理的任务。
class Request(BaseModel):
    # 任务说明。
    text: str = Field(min_length=1, max_length=1000)


# 助理的结论。
class Conclusion(BaseModel):
    # 给用户的答复。
    reply: str = Field(description="给用户的答复")


# 助理任务的结果。
class AssistantResult(BaseModel):
    # 给用户的答复。
    reply: str
    # 期间提交的写动作编号，提交不代表已经执行。
    proposed: list[str]


# 自主节点。
AGENT = AgentSpec(
    role=WRITER,
    instructions="你是公告助理。先查找资料，需要发布时提交公告，最后给出答复。",
    tools=(SEARCH,),
    actions=(PUBLISH,),
    output=Conclusion,
    max_steps=20,
    # 助理只做一件事，不需要子 Agent 与文件工具。
    only_declared=True,
)


async def assist(run: Run, request: Request) -> AssistantResult:
    """执行自主节点。

    Args:
        run: 运行接口。
        request: 任务。

    Returns:
        答复与提交的写动作。
    """
    result = await run_agent(run, AGENT, request.text)
    proposed = [str(ticket.action_id) for ticket in result.tickets]
    return AssistantResult(reply=result.output.reply, proposed=proposed)


# 公告助理。
ASSISTANT = Application(
    name="notice.assistant",
    permission="notice.use",
    input=Request,
    output=AssistantResult,
    handler=assist,
    mode=Mode.DURABLE,
    budget=Budget(wall_s=300, tool_calls=10, model_tokens=50_000),
    tools=(SEARCH,),
    actions=(PUBLISH,),
    models=(WRITER,),
)
