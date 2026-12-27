"""编程 Agent 的声明：任务、报告、实例参数与模型角色。"""

from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from agentweft.contracts import ModelRole


# 哪些操作需要用户审批。沙箱外的命令始终需要审批，不受此设置影响。
class Approvals(StrEnum):
    # 修改文件与执行命令都要审批。
    ASK = "ask"
    # 自动修改文件，执行命令要审批。
    EDITS = "edits"
    # 沙箱内的操作全部自动执行。
    AUTO = "auto"


# 交给编程 Agent 的一轮任务。
class Task(BaseModel):
    # 用户的要求。
    text: str = Field(min_length=1, max_length=100_000)
    # 工作区，相对实例允许的根目录。
    workspace: str = "."
    # 工作目录，相对工作区；命令在这里执行，并从工作区到这里逐级读取 AGENTS.md。
    directory: str = "."
    # 接着哪个任务继续；从同一个任务继续两次得到两个分支。
    continues: UUID | None = None
    # 审批方式。
    approvals: Approvals = Approvals.ASK


# 一个被修改的文件。
class Change(BaseModel):
    # 相对工作区的路径。
    path: str
    # A 新建、M 修改、D 删除、T 改变类型。
    status: str


# 执行过的一条命令。
class Command(BaseModel):
    # 命令文本。
    command: str
    # 退出码；被拒绝或结果不明时为 None。
    exit_code: int | None
    # 是否在沙箱内执行。
    sandboxed: bool


# 完成证据，根据实际执行过的命令得出，不采信模型的说法。
class Verification(BaseModel):
    # no_changes 没有修改；unverified 最后一次修改后没有执行检查；其余为检查结果。
    status: Literal["no_changes", "unverified", "passed", "failed"]
    # 最后一次通过或仍未通过的检查命令。
    check: str | None = None


# 一轮任务的结果。
class Report(BaseModel):
    # Agent 的答复。
    reply: str
    # 本轮修改的文件，不含被 Git 忽略的文件与 `.env`。
    changed: list[Change]
    # 本轮执行过的命令。
    commands: list[Command]
    # 完成证据。
    verification: Verification


# 撤销一轮任务对文件的修改。
class UndoRequest(BaseModel):
    # 工作区，与任务相同。
    workspace: str = "."
    # 要撤销的任务。
    run_id: UUID


# 撤销结果。
class UndoReport(BaseModel):
    # 已恢复的文件。
    restored: list[Change]


# 一个 MCP 工具服务，只能由运维在应用实例中配置，不读取工作区中的配置。
class McpServer(BaseModel):
    # 启动命令，通过标准输入输出通信；与 url 二选一。
    command: list[str] = Field(default_factory=list)
    # HTTP 服务地址。
    url: str = ""
    # 传给启动命令的环境变量名，值取自 Worker 的环境。
    env: list[str] = Field(default_factory=list)
    # 是否在沙箱内启动；需要联网的服务应设为 false。
    sandboxed: bool = True
    # 不需要审批的工具名。
    trusted_tools: list[str] = Field(default_factory=list)


# 实例参数。
class Settings(BaseModel):
    # 允许使用的根目录，`{user}` 会替换成用户编号，使用户之间互相看不到工作区。
    root: str
    # 状态目录，保存快照与执行记录；命令不能修改其中的内容。
    state: str = "~/.agentweft/coding"
    # 模型的上下文长度；达到约 85% 时自动压缩历史。
    context_tokens: int = Field(default=128_000, gt=10_000)
    # 单条命令的默认时限，单位秒。
    command_timeout_s: float = Field(default=600, gt=0)
    # 是否允许沙箱内的命令访问本机端口。只影响 macOS；Linux 上命令始终只有自己的回环网络。
    loopback: bool = False
    # 存放 Skill 的目录，相对工作区。
    skills: list[str] = Field(default_factory=lambda: [".agents/skills"])
    # MCP 工具服务。
    mcp: dict[str, McpServer] = Field(default_factory=dict)


# 编写代码使用的模型。
CODER = ModelRole(name="coder", max_output_tokens=16_384)
# 主模型不可用时改用的模型。
FALLBACK = ModelRole(name="fallback", max_output_tokens=16_384)
