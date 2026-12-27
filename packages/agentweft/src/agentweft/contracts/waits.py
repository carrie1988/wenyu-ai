"""持久任务的等待条件。等待期间释放 Worker，由数据库中的条件唤醒。"""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field


# 等待一个写动作到达终态。由动作执行器写回结果时唤醒。
class ActionWait(BaseModel):
    # 等待类型标记。
    kind: Literal["action"] = "action"
    # 被等待的动作编号。
    action_id: UUID


# 等待到指定时刻，用于轮询外部任务。不占用 Worker。
class TimerWait(BaseModel):
    # 等待类型标记。
    kind: Literal["timer"] = "timer"
    # 唤醒时刻，必须带时区。
    due_at: datetime


# 等待用户或审核人补充输入。由输入接口校验后唤醒。
class InputWait(BaseModel):
    # 等待类型标记。
    kind: Literal["input"] = "input"
    # 展示给用户的问题。
    prompt: str
    # 期望输入的 JSON Schema，接口按它校验。
    schema_: dict[str, object] = Field(alias="schema")
    # 允许提交输入的角色；None 表示只能由任务发起人提交。
    role: str | None = None


# 全部等待类型，按 kind 区分；作为 LangGraph 中断的内容写入检查点。
Wait = Annotated[ActionWait | TimerWait | InputWait, Field(discriminator="kind")]
