"""封装不减少 dcode 的能力，并把它的命令、文件、模型与工具纳入本次执行。升级 dcode 前先通过这里。"""

import asyncio
import json
import os
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from deepagents.backends.local_shell import LocalShellBackend
from deepagents.backends.protocol import ExecuteResponse
from deepagents_code import config as upstream_config
from deepagents_code._cli_context import CLIContextSchema
from deepagents_code.approval_mode import ApprovalMode
from deepagents_code.project_utils import ProjectContext
from jsonschema import Draft202012Validator
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import JsonValue

from agentweft.adapters import dcode_hosting
from agentweft.adapters.chat_model import kernel_model
from agentweft.adapters.conversation import this_turn
from agentweft.adapters.dcode import (
    answer_schema,
    converse_with_dcode,
    dcode_agent,
)
from agentweft.adapters.dcode_hosting import Workplace
from agentweft.adapters.rooted import RootedBackend
from agentweft.contracts import Budget, ModelReply, ModelRole, Run
from agentweft.kernel.catalog import Catalog
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.services import Platform
from agentweft.testing import ScriptedModel, Stack, Users, call_tool
from tests.small import Dsn, Text, application
from tests.telemetry import Observed

# 测试使用的模型角色。
ROLE = ModelRole(name="coder", max_output_tokens=500)
# 用户记忆所在的目录名。
PERSON = "alice-1"


class Place(LocalShellBackend):
    """代替沙箱的执行环境，记录执行过的命令。

    Attributes:
        commands: 执行过的命令。
    """

    def __init__(self, root: Path) -> None:
        """绑定工作目录。

        Args:
            root: 工作目录。
        """
        super().__init__(root_dir=root, virtual_mode=False, inherit_env=True)
        self.commands: list[str] = []

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """记录并执行命令。

        Args:
            command: 命令。
            timeout: 时限，单位秒。

        Returns:
            输出与退出码。
        """
        self.commands.append(command)
        return super().execute(command, timeout=timeout)


class Seen(AgentMiddleware[Any, Any, Any]):
    """记录每个 Agent 调用过的工具。

    Attributes:
        names: 工具名。
    """

    def __init__(self) -> None:
        """创建没有记录的中间件。"""
        self.names: list[str] = []

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        """记录后执行。

        Args:
            request: 工具调用。
            handler: 执行工具的函数。

        Returns:
            工具结果。
        """
        self.names.append(request.tool_call["name"])
        return await handler(request)


class Scene:
    """一个使用 dcode 的长任务。

    Attributes:
        root: 工作目录。
        model: 预先写好回复的模型。
        place: 执行环境。
        seen: 工具记录。
        building: 传给 `dcode_agent` 的参数。
        running: 传给 `converse_with_dcode` 的参数。
        budget: 任务预算。
        tokens: 模型的上下文长度；None 表示未知。
        config: 实例配置的附加字段。
    """

    def __init__(self, base: Path, *steps: Any) -> None:
        """准备工作目录与模型回复。

        Args:
            base: 临时目录。
            steps: 模型依次给出的回复。
        """
        self.root = base / "work"
        self.root.mkdir()
        self.model = ScriptedModel(*steps)
        self.place, self.seen = Place(self.root), Seen()
        self.building: dict[str, Any] = {
            "workplace": Workplace(self.place, base / "artifacts"),
            "cwd": self.root,
            "project_context": ProjectContext(self.root, self.root),
        }
        self.running: dict[str, Any] = {"mode": ApprovalMode.YOLO}
        self.budget = Budget(wall_s=60, tool_calls=20, model_tokens=100_000)
        self.tokens: int | None = None
        self.config: dict[str, Any] = {}

    def write(self, path: str, text: str) -> None:
        """在工作目录中写入文件。

        Args:
            path: 相对路径。
            text: 内容。
        """
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_text(text)

    async def handle(self, run: Run, data: Text) -> Text:
        """与 Agent 对话一轮。

        Args:
            run: 运行接口。
            data: 用户的要求。

        Returns:
            答复。
        """
        model = kernel_model(run, ROLE, narrated=True, context_tokens=self.tokens)
        async with dcode_agent(run, model, PERSON, middleware=[self.seen], **self.building) as (
            agent,
            _,
        ):
            state = await converse_with_dcode(run, agent, data.text, **self.running)
        return Text(text=this_turn(run, state)[-1].text)

    def play(self, dsn: Dsn, *answers: Any, state: str = "succeeded") -> dict[str, Any]:
        """执行到结束，依次回答等待项。

        Args:
            dsn: 由角色得出连接串。
            answers: 依次给出的回答，每个对应当时的第一个等待项。
            state: 期望的最终状态。

        Returns:
            任务，`shown` 是出现过的等待项，`spoken` 是全部事件。
        """

        async def scenario() -> dict[str, Any]:
            """启动任务并回答。"""
            catalog, users = Catalog("1"), Users({"alice": {"demo"}})
            catalog.model("primary", self.model)
            catalog.add(application("code", self.handle, models=(ROLE,), budget=self.budget))
            config = {"models": {"coder": {"client": "primary", "model": "scripted"}}}
            entry = InstanceEntry(
                tenant="local", id="code", application="code", config=config | self.config
            )
            platform = Platform(catalog=catalog, identity=users, access=users)
            async with Stack.running(platform, [entry], dsn) as stack:
                run_id = await stack.start("alice", "code", {"text": "做事"})
                shown = []
                for answer in answers:
                    view = await stack.wait("alice", run_id, "waiting")
                    shown.append(view["waits"][0]["detail"])
                    address = f"/v1/runs/{run_id}/inputs/{view['waits'][0]['wait_id']}"
                    async with stack.client("alice") as client:
                        reply = await client.post(address, json={"value": answer})
                    assert reply.is_success, reply.text
                view = await stack.wait("alice", run_id, state)
                async with stack.client("alice") as client:
                    events = (await client.get(f"/v1/runs/{run_id}/events")).text
                spoken = [json.loads(line[6:]) for line in events.splitlines() if "data:" in line]
                return {**view, "shown": shown, "spoken": spoken}

        return asyncio.run(scenario())

    def text_of(self, request: int = 0) -> str:
        """取得模型某次请求的全部内容。

        Args:
            request: 第几次请求。

        Returns:
            消息与工具的文本。
        """
        asked = self.model.requests[request]
        return str(asked.messages) + str(asked.tools)

    def results(self, request: int = -1) -> list[str]:
        """取得模型某次请求中看到的工具结果。

        Args:
            request: 第几次请求。

        Returns:
            工具结果。
        """
        messages: Any = self.model.requests[request].messages
        return [str(item["content"]) for item in messages if item["role"] == "tool"]


def _described(name: str, description: str) -> str:
    """生成 Skill 或子 Agent 的说明文件。

    Args:
        name: 名称。
        description: 用途，后面可以附加其他字段。

    Returns:
        文件内容。
    """
    return f"---\nname: {name}\ndescription: {description}\n---\n正文"


@pytest.fixture
def scene(tmp_path: Path) -> Callable[..., Scene]:
    """提供创建场景的函数。

    Args:
        tmp_path: 临时目录。

    Returns:
        由模型回复得出场景的函数。
    """
    return lambda *steps: Scene(tmp_path, *steps)


@pytest.fixture
def sealed(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """禁止 dcode 使用自带的本机环境，用来证明没有绕过执行环境的读写。

    Args:
        monkeypatch: 替换工具。

    Yields:
        禁止期间。
    """

    def refuse(**_: Any) -> Any:
        """拒绝创建。"""
        raise AssertionError("绕过了给定的执行环境")

    monkeypatch.setattr(dcode_hosting, "LocalShellBackend", refuse)
    monkeypatch.setattr(dcode_hosting, "FilesystemBackend", refuse)
    yield


@pytest.mark.usefixtures("sealed")
def test_everything_is_on_by_default_and_stays_inside_the_workplace(
    dsn: Dsn, scene: Callable[..., Scene]
) -> None:
    """记忆、Skill、项目子 Agent、文件工具与命令默认可用，并且都在给定的执行环境中进行。"""
    play = scene(
        "",
        call_tool("execute", command="cat new.txt"),
        "完成",
    )
    path = str(play.root / "new.txt")
    play.model.steps[0] = call_tool("write_file", file_path=path, content="新内容")
    play.write("AGENTS.md", "项目说明在此")
    play.write(
        ".agents/skills/release/SKILL.md", "---\nname: release\ndescription: 发布流程\n---\n"
    )
    play.write(
        ".deepagents/agents/critic/AGENTS.md", "---\nname: critic\ndescription: 审查专家\n---\n审查"
    )
    memory = Path(os.environ["DEEPAGENTS_HOME"], PERSON, "AGENTS.md")
    memory.parent.mkdir(parents=True, exist_ok=True)
    memory.write_text("用户偏好在此")
    play.building |= {"enable_interpreter": True}
    done = play.play(dsn)
    assert done["output"] == {"text": "完成"}
    assert "新内容" in play.results()[-1] and "cat new.txt" in play.place.commands
    shown = play.text_of()
    assert all(text in shown for text in ("项目说明在此", "用户偏好在此", "发布流程", "审查专家"))
    names = {item["function"]["name"] for item in play.model.requests[0].tools}  # type: ignore[index, call-overload]
    assert names >= {
        *("ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "execute"),
        *("task", "ask_user", "js_eval", "compact_conversation"),
    }
    assert done["usage"]["tool_calls"] == 2
    assert play.seen.names == ["write_file", "execute"]


@pytest.mark.usefixtures("sealed")
def test_users_approve_and_answer_in_the_formats_dcode_expects(
    dsn: Dsn, scene: Callable[..., Scene]
) -> None:
    """审批时能看到命令与工作目录；回答的格式在提交时校验；拒绝的理由与回答都能到达模型。"""
    questions: list[JsonValue] = [{"question": "选哪个", "type": "text"}]
    play = scene(
        call_tool("execute", command="touch refused"),
        call_tool("execute", command="touch allowed"),
        call_tool("ask_user", questions=questions),
        "完成",
    )
    play.running = {}
    done = play.play(
        dsn,
        {"decisions": [{"type": "reject", "message": "不要创建"}]},
        {"decisions": [{"type": "approve"}]},
        {"answers": ["甲"]},
    )
    assert not (play.root / "refused").exists() and (play.root / "allowed").exists()
    first, _, last = play.results()
    assert "不要创建" in first and "甲" in last
    assert f"Working Directory: {play.root}" in str(done["shown"][0])
    approval, _, question = (Draft202012Validator(item["schema"]) for item in done["shown"])
    assert not approval.is_valid({"decisions": []})
    assert not approval.is_valid({"decisions": [{"type": "edit", "edited_action": {}}]})
    assert not question.is_valid({"answers": ["甲", "乙"]})
    assert question.is_valid({"status": "cancelled"})


@pytest.mark.usefixtures("sealed")
def test_the_classifier_reviews_actions_in_auto_mode(dsn: Dsn, scene: Callable[..., Scene]) -> None:
    """分类器可以代替用户审批，它的调用同样计入用量，内容不展示给用户。"""

    def verdict(allowed: bool) -> ModelReply:
        """给出一项审查结果。"""
        decision = "allow" if allowed else "deny"
        item: dict[str, JsonValue] = {"action_index": 0, "decision": decision, "reason": "理由"}
        return call_tool("_ClassifierBatch", decisions=[{**item, "category": "other_policy"}])

    play = scene(
        call_tool("execute", command="touch allowed"),
        verdict(True),
        call_tool("execute", command="touch refused"),
        verdict(False),
        "完成",
    )
    play.building["auto_mode_enabled"] = True
    play.running["mode"] = ApprovalMode.AUTO
    done = play.play(dsn)
    assert (play.root / "allowed").exists() and not (play.root / "refused").exists()
    assert done["usage"]["input_tokens"] == 50 and "理由" in play.results()[-1]


@pytest.mark.usefixtures("sealed")
def test_subagents_share_the_workplace_budget_and_middleware(
    dsn: Dsn, scene: Callable[..., Scene]
) -> None:
    """子 Agent 与主 Agent 受到相同的控制，退出码如实返回，它的文字带有名称。"""
    steps = (
        call_tool("task", description="运行", subagent_type="general-purpose"),
        call_tool("execute", command="exit 3"),
        "子完成",
    )
    play = scene(*steps, "完成")
    done = play.play(dsn)
    assert play.seen.names == ["task", "execute"] and done["usage"]["tool_calls"] == 2
    assert "exit code 3" in play.results(2)[-1]
    said: dict[str, str] = {}
    for item in done["spoken"]:
        if text := item.get("text"):
            said[item.get("agent", "")] = said.get(item.get("agent", ""), "") + text
    assert said == {"": "完成", "general-purpose": "子完成"}


@pytest.mark.usefixtures("sealed")
def test_tools_of_the_agent_are_recorded_when_allowed(
    dsn: Dsn, scene: Callable[..., Scene], observed: Observed
) -> None:
    """实例允许记录正文后，dcode 自带工具的参数与结果同样写入链路。"""
    play = scene(call_tool("execute", command="expr 40 + 2"), "完成")
    play.config = {"record_content_chars": 1_000}
    done = play.play(dsn)
    [span] = [item for item in observed.spans(done["trace_id"]) if item.name == "tool execute"]
    found = dict(span.attributes or {})
    assert "expr 40 + 2" in str(found["input.value"]) and "42" in str(found["output.value"])


@pytest.mark.usefixtures("sealed")
def test_subagents_cannot_exceed_the_budget(dsn: Dsn, scene: Callable[..., Scene]) -> None:
    """子 Agent 用尽工具预算时立即结束；主 Agent 得知原因后可以收尾，但不能再使用工具。"""
    play = scene(
        call_tool("task", description="运行", subagent_type="general-purpose"),
        call_tool("execute", command="touch late"),
        call_tool("execute", command="touch later"),
    )
    play.budget = Budget(wall_s=60, tool_calls=1, model_tokens=1_000)
    done = play.play(dsn, state="failed")
    assert done["error"]["code"] == "budget_exhausted" and "failed" in play.results()[-1]
    assert not (play.root / "late").exists() and not (play.root / "later").exists()


class Other(GenericFakeChatModel):
    """按名称创建的另一个模型。"""

    def bind_tools(self, tools: Any, **options: Any) -> Any:
        """忽略工具。

        Args:
            tools: 未使用。
            options: 未使用。

        Returns:
            自身。
        """
        return self

    def _get_ls_params(self, stop: list[str] | None = None, **options: Any) -> Any:
        """返回模型标识。

        Args:
            stop: 未使用。
            options: 未使用。

        Returns:
            供应方与名称。
        """
        return {"ls_provider": "other-vendor", "ls_model_name": "gpt-9"}


@pytest.mark.usefixtures("sealed")
@pytest.mark.parametrize("by_subagent", [True, False])
def test_models_chosen_by_name_are_counted(
    dsn: Dsn, scene: Callable[..., Scene], monkeypatch: pytest.MonkeyPatch, by_subagent: bool
) -> None:
    """子 Agent 自带的模型、运行时改用的模型都计入用量，并受同样的中间件约束。"""
    usage = {"input_tokens": 1_000, "output_tokens": 1, "total_tokens": 1_001}
    call = {"name": "execute", "args": {"command": "touch made"}, "id": "1"}
    replies = iter(
        [AIMessage("", tool_calls=[call]), AIMessage("另一个模型", usage_metadata=usage)]
    )

    def create(name: str, **_: Any) -> upstream_config.ModelResult:
        """代替访问网络的模型。"""
        return upstream_config.ModelResult(Other(messages=replies), "gpt-9", "openai")

    monkeypatch.setattr(dcode_hosting, "_original_create_model", create)
    if by_subagent:
        play = scene(call_tool("task", description="审查", subagent_type="critic"), "完成")
        text = _described("critic", "审查\nmodel: openai:gpt-9")
        play.write(".deepagents/agents/critic/AGENTS.md", text)
    else:
        play = scene()
        play.running["context"] = CLIContextSchema(model="openai:gpt-9")
    done = play.play(dsn)
    assert done["output"]["text"] == ("完成" if by_subagent else "另一个模型")
    assert done["usage"]["input_tokens"] == 1_000 + 10 * len(play.model.requests)
    assert play.seen.names[-1] == "execute" and (play.root / "made").exists()


@pytest.mark.usefixtures("sealed")
def test_long_conversations_are_archived_in_the_workplace(
    dsn: Dsn, scene: Callable[..., Scene], tmp_path: Path
) -> None:
    """历史过长时压缩，原文保存在执行环境中，模型可以再次读取。"""
    play = scene("", "摘要", "完成")
    play.write("big.txt", "\n".join(str(number) * 20 for number in range(4_000)))
    path = str(play.root / "big.txt")
    play.model.steps[0] = call_tool("read_file", file_path=path, limit=900)
    play.tokens = 12_000
    assert play.play(dsn)["output"] == {"text": "完成"}
    (archive,) = (tmp_path / "artifacts" / "conversation_history").iterdir()
    assert "摘要" in play.text_of(-1) and str(archive) in play.text_of(-1)


@pytest.mark.usefixtures("sealed")
def test_results_are_graded_inside_the_workplace(dsn: Dsn, scene: Callable[..., Scene]) -> None:
    """设定验收标准后由评审模型核对，它只能读取工作目录。"""
    passed: JsonValue = {"name": "文件存在", "passed": True}
    looking = call_tool("read_file", file_path="/a.txt")
    play = scene(
        "做好了",
        replace(looking, text="我来核对"),
        call_tool("GraderResponse", result="satisfied", explanation="符合", criteria=[passed]),
    )
    play.write("a.txt", "文件内容")
    play.running["state"] = {"rubric": "a.txt 存在"}
    done = play.play(dsn)
    assert done["output"] == {"text": "做好了"}
    assert "文件内容" in play.results()[-1] and not play.model.steps
    # 评审过程不是对用户说的话。
    assert "我来核对" not in str(done["spoken"])


@pytest.mark.parametrize("hosted", [True, False])
def test_commands_can_be_disabled_or_run_on_this_machine(
    dsn: Dsn, scene: Callable[..., Scene], hosted: bool
) -> None:
    """关闭命令时只提供文件工具；不指定执行环境时与 dcode 原来的行为相同。"""
    play = scene(call_tool("execute", command="touch made") if not hosted else "完成", "完成")
    if hosted:
        play.building["enable_shell"] = False
    else:
        del play.building["workplace"]
    play.play(dsn)
    assert ("'execute'" in play.text_of()) is not hosted
    assert (play.root / "made").exists() is not hosted and not any(
        "touch" in item for item in play.place.commands
    )


def test_conversation_outside_the_agent_is_refused(dsn: Dsn, scene: Callable[..., Scene]) -> None:
    """离开 `dcode_agent` 的范围后控制已经失效，此时对话会得到明确的说明。"""
    play = scene("完成")

    async def late(run: Run, data: Text) -> Text:
        """离开之后才对话。"""
        model = kernel_model(run, ROLE)
        async with dcode_agent(run, model, PERSON, **play.building) as (agent, _):
            pass
        await converse_with_dcode(run, agent, data.text)
        return data

    play.handle = late  # type: ignore[method-assign]
    assert "dcode_agent" in play.play(dsn, state="failed")["error"]["message"]
    assert not play.model.requests


def test_a_directory_can_be_presented_as_the_root(tmp_path: Path) -> None:
    """以目录为根时，路径在两个方向上转换，并且不能离开该目录。"""
    (tmp_path / "inner").mkdir()
    (tmp_path / "secret.txt").write_text("外面")
    rooted = RootedBackend(Place(tmp_path), str(tmp_path / "inner"))

    rooted.write("/a.txt", "一 二")
    edited = rooted.edit("/a.txt", "二", "三")
    rooted.upload_files([("/b.txt", b"b")])
    listed: Any = rooted.ls("/")
    found: Any = rooted.glob("*.txt")
    matched: Any = rooted.grep("三")
    downloaded, deleted = rooted.download_files(["/b.txt"]), rooted.delete("/b.txt")
    read: Any = rooted.read("/a.txt")
    assert (edited.path, deleted.path, downloaded[0].path) == ("/a.txt", "/b.txt", "/b.txt")
    assert {item["path"] for item in listed.entries} == {"/a.txt", "/b.txt"}
    assert {item["path"] for item in found.matches} == {"/a.txt", "/b.txt"}
    assert [item["path"] for item in matched.matches] == ["/a.txt"]
    assert downloaded[0].content == b"b" and read.file_data["content"] == "一 三"
    with pytest.raises(ValueError, match="不能包含"):
        rooted.read("/../secret.txt")


def test_other_interrupts_are_not_restricted() -> None:
    """技能目录的信任确认有固定格式；不认识的中断不校验，由上游自己处理。"""
    trust = Draft202012Validator(answer_schema({"type": "skill_trust", "skill": "a"}))
    assert trust.is_valid({"approved": True}) and not trust.is_valid({})
    assert answer_schema({"type": "hook"}) == {} and answer_schema("继续吗") == {}
