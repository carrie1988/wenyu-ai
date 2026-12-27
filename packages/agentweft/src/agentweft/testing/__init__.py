"""给应用开发者的测试工具。线上进程不得导入。

- `Bench`：不需要数据库，直接执行短请求。
- `Stack`：在一个进程内运行接口、Worker 与执行器，测试长任务、审批与写动作。
- `ScriptedModel`：按预先写好的内容回复的模型。
- `Users`：用固定的用户与权限代替公司身份系统。
- `check_connector`：检查写动作连接器是否符合约定，生成联调报告。
"""

from agentweft.testing.bench import Bench, Outcome
from agentweft.testing.connectors import (
    Check,
    CheckState,
    ConnectorReport,
    Probe,
    Situation,
    check_connector,
)
from agentweft.testing.models import ScriptedModel, call_tool, reply_json
from agentweft.testing.stack import Stack
from agentweft.testing.users import Users

__all__ = [
    "Bench",
    "Check",
    "CheckState",
    "ConnectorReport",
    "Outcome",
    "Probe",
    "ScriptedModel",
    "Situation",
    "Stack",
    "Users",
    "call_tool",
    "check_connector",
    "reply_json",
]
