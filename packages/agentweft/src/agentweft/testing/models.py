"""按预先写好的内容回复的模型，使测试不依赖真实模型，结果固定。"""

import dataclasses
import json
import uuid
from collections.abc import AsyncGenerator, Callable

from pydantic import BaseModel, JsonValue

from agentweft.contracts import ModelReply, ModelRequest, ToolCallRequest

# 一次回复：固定内容，要抛出的错误，或根据请求得出回复的函数。
type Step = ModelReply | str | Exception | Callable[[ModelRequest], ModelReply | str]


def reply_json(value: BaseModel | JsonValue) -> ModelReply:
    """生成结构化回复。

    Args:
        value: 数据模型或 JSON 值。

    Returns:
        内容为 JSON 文本的回复。
    """
    data = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    return ModelReply(json.dumps(data, ensure_ascii=False), (), 10, 5)


def call_tool(name: str, **arguments: JsonValue) -> ModelReply:
    """生成一次工具调用。

    Args:
        name: 工具或写动作名称，按声明书写即可。
        arguments: 参数。

    Returns:
        只包含一次工具调用的回复。需要同时调用多个工具时，合并多个回复的 `tool_calls`。
    """
    text = json.dumps(arguments, ensure_ascii=False)
    call = ToolCallRequest(
        id=f"call-{uuid.uuid4().hex}", name=name.replace(".", "_"), arguments=text
    )
    return ModelReply("", (call,), 10, 5)


class ScriptedModel:
    """依次使用预先写好的回复，用完后报错，避免测试在无意中多调用模型。

    Attributes:
        steps: 尚未使用的回复。
        requests: 收到的全部请求，供测试核对提示词与可见工具。
    """

    def __init__(self, *steps: Step, always: Step | None = None) -> None:
        """写好回复。

        Args:
            steps: 依次使用的回复。
            always: 用完之后一直使用的回复；None 表示报错。
        """
        self.steps = list(steps)
        self.requests: list[ModelRequest] = []
        self._always = always

    async def complete(self, request: ModelRequest) -> ModelReply:
        """返回下一个回复。

        Args:
            request: 调用内容。

        Returns:
            回复。没有写明用量时按 10 个输入令牌、5 个输出令牌计。

        Raises:
            AssertionError: 回复已经用完。
        """
        self.requests.append(request)
        step = self.steps.pop(0) if self.steps else self._always
        if step is None:
            raise AssertionError("测试没有准备足够的模型回复")
        if isinstance(step, Exception):
            raise step
        reply = step(request) if callable(step) else step
        return ModelReply(reply, (), 10, 5) if isinstance(reply, str) else reply

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelReply]:
        """把下一个回复逐字返回。

        Args:
            request: 调用内容。

        Yields:
            文字片段；最后一段带有工具调用与用量。
        """
        reply = await self.complete(request)
        for character in reply.text:
            yield ModelReply(character)
        yield dataclasses.replace(reply, text="")
