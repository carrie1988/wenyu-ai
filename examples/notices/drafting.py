"""Skill 与 MCP 示例：Agent 按团队的写作规范起草公告，并从 MCP 服务查管理规定。只起草，不发布。"""

from pathlib import Path
from typing import Any

from deepagents import FilesystemPermission
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from pydantic import BaseModel, Field

from agentweft.adapters.deepagents import AgentSpec, run_agent
from agentweft.contracts import Application, Budget, Mode, Run
from examples.notices.contracts import RULES, WRITER, Notice

# 团队 Skill：随代码评审与发布，全体用户共用。每个子目录是一个 Skill，至少包含 `SKILL.md`。
# 只有这个目录映射到磁盘，并且禁止写入；Agent 的其他文件只在内存中。
TEAM_SKILLS: dict[str, Any] = {
    "skills": ["/skills/"],
    "backend": CompositeBackend(
        default=StateBackend(),
        routes={"/skills/": FilesystemBackend(root_dir=Path(__file__).parent / "skills")},
    ),
    "permissions": [FilesystemPermission(operations=["write"], paths=["/skills/**"], mode="deny")],
}


# 起草要求。
class DraftRequest(BaseModel):
    # 公告要说明的事情。
    text: str = Field(min_length=1, max_length=1000)
    # 本人的 Skill，例如 `my-style`，或指定版本的 `my-style@2`；为空时只用团队规范。
    style: str | None = Field(default=None, max_length=100)


# 自主节点。Skill 的正文由模型用自带的 `read_file` 读取，因此不能设置 `only_declared=True`。
AGENT = AgentSpec(
    role=WRITER,
    instructions="你是公告起草助手。先阅读适用的 Skill，再查管理规定，最后给出草稿。",
    tools=(RULES,),
    output=Notice,
    max_steps=30,
)


async def draft(run: Run, request: DraftRequest) -> Notice:
    """起草一份公告。

    Args:
        run: 运行接口。
        request: 起草要求。

    Returns:
        草稿。
    """
    text = request.text
    if request.style:
        # 个人 Skill 由用户自己编写，属于不可信内容：放在用户消息中，不放进系统指令。
        skill = await run.skill(request.style)
        text = f"{text}\n\n我的写作要求：\n{skill.document}"
    return (await run_agent(run, AGENT, text, **TEAM_SKILLS)).output


# 公告起草。`skills=True` 开放个人 Skill 的保存与启用接口，团队 Skill 不需要它。
DRAFTING = Application(
    name="notice.drafting",
    permission="notice.use",
    input=DraftRequest,
    output=Notice,
    handler=draft,
    mode=Mode.DURABLE,
    budget=Budget(wall_s=300, tool_calls=10, model_tokens=50_000),
    tools=(RULES,),
    models=(WRITER,),
    skills=True,
)
