"""任务事件。每个任务内序号连续，断线后按序号续读。"""

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, JsonValue


# 事件类型，对外稳定。客户端必须忽略不认识的类型。
class EventKind(StrEnum):
    # 已受理，尚未开始。
    ACCEPTED = "run.accepted"
    # Worker 开始或接管执行。
    STARTED = "run.started"
    # 任务进入等待，释放 Worker。
    WAITING = "run.waiting"
    # 阶段进度，供界面展示。
    PROGRESS = "progress"
    # 追加一段回复文字，内容为 `{"text": "…"}`。
    TEXT_DELTA = "text.delta"
    # 用新内容替换此前的回复文字，内容格式同上。
    TEXT_REPLACE = "text.replace"
    # 产生一个产物，只包含引用。
    ARTIFACT = "artifact"
    # 写动作状态变化。
    ACTION = "action.updated"
    # 终态：成功。
    SUCCEEDED = "run.succeeded"
    # 终态：失败。
    FAILED = "run.failed"
    # 终态：已取消。
    CANCELLED = "run.cancelled"


# 对外事件。存储于 `agentweft.run_events`，由事件接口以 SSE 输出。
class RunEvent(BaseModel):
    # 任务编号。
    run_id: UUID
    # 任务内从 1 开始的连续序号，同时作为 SSE 的事件编号。
    seq: int
    # 事件类型；保留为字符串以兼容新增类型。
    kind: str
    # 事件内容，不含令牌与未授权正文。
    payload: dict[str, JsonValue]
    # 写入时刻，带时区。
    created_at: datetime
