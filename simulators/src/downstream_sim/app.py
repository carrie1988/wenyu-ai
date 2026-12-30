"""下游系统模拟器：读接口、写接口、模型接口和 MCP 服务各一个，用来开发应用与验证故障处理。

它不模拟任何真实业务，只模拟下游的行为：是否认幂等键、是否能查询结果、以及各种失败方式。
数据只保存在内存，重启后清空。
"""

import asyncio
import itertools
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from downstream_sim.faults import Fault, FaultPlan, commit_with_fault
from downstream_sim.rules import create_rules_service

# 幂等键请求头。
IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key", min_length=8)]
# 供读接口查询的固定内容。
ARTICLES = [
    {"id": "A1", "title": "办公区开放时间", "text": "工作日八点到二十点开放。"},
    {"id": "A2", "title": "访客登记", "text": "访客需要在前台登记。"},
    {"id": "A3", "title": "消防演练", "text": "每季度组织一次消防演练。"},
]


# 创建记录的入参。
class RecordRequest(BaseModel):
    # 标题。
    title: str
    # 正文。
    body: str


# OpenAI 兼容的对话请求，只解析用得到的字段。
class ChatRequest(BaseModel):
    # 允许并忽略其他参数。
    model_config = ConfigDict(extra="allow")
    # 模型名，原样返回。
    model: str
    # 消息列表。
    messages: list[dict[str, Any]]
    # 是否流式返回。
    stream: bool = False
    # 结构化输出要求；None 表示自由文本。
    response_format: dict[str, Any] | None = None


class Records:
    """写接口的内存数据。只在单个事件循环内使用。

    Attributes:
        created: 按发生顺序记录的写入，测试据此统计实际生效的次数。
        by_key: 幂等键到首次写入的映射。
        keyed: 是否认幂等键；为 False 时相同的键会重复写入。
    """

    def __init__(self) -> None:
        """创建空数据，默认认幂等键。"""
        self.created: list[dict[str, Any]] = []
        self.by_key: dict[str, dict[str, Any]] = {}
        self.keyed = True
        self._numbers = itertools.count(1)

    def create(self, key: str, body: RecordRequest) -> dict[str, Any]:
        """写入一条记录。

        Args:
            key: 幂等键。
            body: 内容。

        Returns:
            回执。认幂等键时，相同的键返回第一次的回执，不再写入。

        Raises:
            HTTPException: 相同的键带有不同内容。
        """
        earlier = self.by_key.get(key)
        if earlier is not None and self.keyed:
            if earlier["content"] != body.model_dump():
                raise HTTPException(409, "幂等键已用于其他内容")
            return self._receipt(earlier)
        record = {"record_id": f"R{next(self._numbers):06d}", "content": body.model_dump()}
        self.created.append(record)
        self.by_key.setdefault(key, record)
        return self._receipt(record)

    def find(self, key: str) -> dict[str, Any]:
        """按幂等键查询写入结果。

        Args:
            key: 幂等键。

        Returns:
            回执。

        Raises:
            HTTPException: 没有找到，状态码 404。
        """
        if key not in self.by_key:
            raise HTTPException(404, "没有该请求的结果")
        return self._receipt(self.by_key[key])

    @staticmethod
    def _receipt(record: dict[str, Any]) -> dict[str, Any]:
        """生成回执。

        Args:
            record: 记录。

        Returns:
            只包含记录编号的回执。
        """
        return {"record_id": record["record_id"]}


# 设置模拟器行为的请求体，省略的项保持不变。
class Behaviour(BaseModel):
    # 之后若干次写入依次使用的故障。
    faults: list[Fault] | None = None
    # 是否认幂等键。
    keyed: bool | None = None
    # 每次读取、写入与模型调用在返回之前等待的时间，单位秒。写入在等待之前已经生效。
    delay_s: float | None = Field(default=None, ge=0, le=60)


class Pace:
    """下游的响应快慢，由各接口共用。

    Attributes:
        delay_s: 返回之前等待的时间，单位秒。
    """

    def __init__(self) -> None:
        """默认立即返回。"""
        self.delay_s = 0.0

    async def hold(self) -> None:
        """等待设定的时间。"""
        if self.delay_s:
            await asyncio.sleep(self.delay_s)


def create_app(host: str = "127.0.0.1") -> FastAPI:
    """创建一个数据独立的模拟器。

    Args:
        host: 监听地址。为本机地址时，MCP 服务拒绝以其他主机名发来的请求。

    Returns:
        已注册全部接口的应用。
    """
    rules = create_rules_service()
    service = rules.streamable_http_app(stateless_http=True, json_response=True, host=host)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        """MCP 服务需要在应用运行期间保持启动。"""
        async with rules.session_manager.run():
            yield

    app = FastAPI(title="下游系统模拟器", lifespan=lifespan)
    app.router.routes.extend(service.routes)
    pace = Pace()
    _add_articles(app, pace)
    _add_records(app, pace)
    _add_model(app, pace)
    return app


def _add_articles(app: FastAPI, pace: Pace) -> None:
    """注册读接口。

    Args:
        app: 目标应用。
        pace: 响应快慢。
    """

    @app.get("/articles")
    async def search(keyword: str = "") -> dict[str, Any]:
        """按标题与正文查找，没有关键词时返回全部。"""
        await pace.hold()
        found = [item for item in ARTICLES if keyword in item["title"] + item["text"]]
        return {"items": found, "internal_cost": 1}


def _add_records(app: FastAPI, pace: Pace) -> None:
    """注册写接口、按键查询，以及供测试使用的控制接口。

    Args:
        app: 目标应用。
        pace: 响应快慢。
    """
    records, plan = Records(), FaultPlan()

    @app.post("/records", status_code=201)
    async def create(body: RecordRequest, key: IdempotencyKey) -> dict[str, Any]:
        """写入一条记录，按预先安排的故障执行。"""

        async def commit() -> dict[str, Any]:
            """产生实际写入。"""
            return records.create(key, body)

        receipt = await commit_with_fault(plan.next(), commit)
        await pace.hold()
        return receipt

    @app.get("/records/by-key/{key}")
    async def find(key: str) -> dict[str, Any]:
        """按幂等键查询写入结果。"""
        return records.find(key)

    @app.get("/_sim/records")
    async def created() -> list[dict[str, Any]]:
        """列出实际生效的写入，只供测试核对。"""
        return records.created

    @app.put("/_sim/behaviour", status_code=204)
    async def behave(body: Behaviour) -> None:
        """设置故障、幂等行为与响应快慢，只供测试使用。"""
        if body.faults is not None:
            plan.queue = list(body.faults)
        if body.keyed is not None:
            records.keyed = body.keyed
        if body.delay_s is not None:
            pace.delay_s = body.delay_s


def _add_model(app: FastAPI, pace: Pace) -> None:
    """注册 OpenAI 兼容的模型接口。返回固定格式的内容，不代表真实模型质量。

    Args:
        app: 目标应用。
        pace: 响应快慢。
    """

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest) -> Any:
        """回显最后一条用户消息；要求结构化输出时，填入符合格式的内容。"""
        await pace.hold()
        asked = [m.get("content") for m in body.messages if m.get("role") == "user"]
        text = f"模拟回复：{asked[-1] if asked else '（没有用户消息）'}"
        if schema := (body.response_format or {}).get("json_schema", {}).get("schema"):
            text = json.dumps(_sample(schema, schema.get("$defs", {}), text), ensure_ascii=False)
        if body.stream:
            return StreamingResponse(_stream(body.model, text), media_type="text/event-stream")
        message = {"role": "assistant", "content": text}
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        return {"id": "sim", "object": "chat.completion", "model": body.model} | {
            "created": 0,
            "choices": [choice],
            "usage": usage,
        }


def _sample(schema: dict[str, Any], shared: dict[str, Any], text: str) -> Any:
    """生成一个符合 JSON Schema 的最小内容，只支持常用类型。

    Args:
        schema: 当前层的格式。
        shared: 共用的格式定义。
        text: 填入文本字段的内容。

    Returns:
        JSON 值。
    """
    if reference := schema.get("$ref"):
        return _sample(shared[reference.rsplit("/", 1)[-1]], shared, text)
    if "enum" in schema:
        return schema["enum"][0]
    match schema.get("type"):
        case "object":
            fields = schema.get("properties", {})
            return {name: _sample(item, shared, text) for name, item in fields.items()}
        case "array":
            return []
        case "boolean":
            return True
        case "integer" | "number":
            return schema.get("minimum", 1)
        case _:
            return text[: schema.get("maxLength")]


async def _stream(model: str, text: str) -> AsyncIterator[str]:
    """按 OpenAI 流式格式逐段输出。

    Args:
        model: 模型名。
        text: 完整回复。

    Yields:
        SSE 数据行，倒数第二行是用量，最后一行是 `[DONE]`。
    """
    chunk = {"id": "sim", "object": "chat.completion.chunk", "model": model, "created": 0}
    parts: list[tuple[dict[str, str], str | None]] = [
        ({"content": text[i : i + 8]}, None) for i in range(0, len(text), 8)
    ]
    for delta, reason in [*parts, ({}, "stop")]:
        choice = {"index": 0, "delta": delta, "finish_reason": reason}
        yield f"data: {json.dumps({**chunk, 'choices': [choice]}, ensure_ascii=False)}\n\n"
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    yield f"data: {json.dumps({**chunk, 'choices': [], 'usage': usage})}\n\n"
    yield "data: [DONE]\n\n"
