"""核对 Deep Agents 默认暴露给模型的工具，以及用公开 HarnessProfile 收紧后的结果。模型为本地脚本，不联网。"""

from deepagents import create_deep_agent
from deepagents.profiles.harness.harness_profiles import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    register_harness_profile,
)
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

SEEN = []


class Probe(FakeMessagesListChatModel):
    """记录每次绑定到模型的工具名。model_name 用于匹配 profile。"""

    model_name: str = "probe"

    def bind_tools(self, tools, **kwargs):
        SEEN.append(sorted(getattr(t, "name", None) or getattr(t, "__name__", str(t)) for t in tools))
        return self

    def _get_ls_params(self, stop=None, **kwargs):
        return {"ls_provider": "wenyu", "ls_model_name": self.model_name, "ls_model_type": "chat"}


def read_record() -> str:
    """读取一条已授权记录。"""
    return "ok"


def visible(label):
    SEEN.clear()
    agent = create_deep_agent(model=Probe(responses=[AIMessage(content="done")]), tools=[read_record])
    agent.invoke({"messages": [{"role": "user", "content": "hi"}]})
    print(label, len(SEEN[-1]) if SEEN else 0, SEEN[-1] if SEEN else [])


visible("默认:")
FILE_TOOLS = frozenset({"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "execute", "write_todos"})
locked = HarnessProfile(
    excluded_tools=FILE_TOOLS,
    general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
)
for key in ("wenyu", "wenyu:probe", "probe"):
    try:
        register_harness_profile(key, locked)
    except Exception as exc:  # 探针需要看到各种键的接受情况
        print("register", key, type(exc).__name__, exc)
visible("收紧:")
