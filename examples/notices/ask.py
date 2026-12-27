"""短请求示例：查资料、流式回答、保存会话。"""

from pydantic import BaseModel, Field

from agentweft.contracts import Application, Budget, EventKind, Message, Mode, Run
from examples.notices.contracts import SEARCH, WRITER, ArticleQuery

# 会话中最多保留的问题数量。
_HISTORY = 5


# 问题。
class Question(BaseModel):
    # 问题内容。
    text: str = Field(min_length=1, max_length=500)
    # 检索关键词；为空时使用全部文章。
    keyword: str = ""


# 回答。
class Answer(BaseModel):
    # 回答内容。
    text: str
    # 依据的文章编号。
    sources: list[str]


# 会话状态。
class History(BaseModel):
    # 最近的问题。
    questions: list[str] = Field(default_factory=list)


async def answer(run: Run, question: Question) -> Answer:
    """根据文章回答问题。

    Args:
        run: 运行接口。
        question: 问题。

    Returns:
        回答与依据。
    """
    history = await run.load_session(History)
    found = await run.call(SEARCH, ArticleQuery(keyword=question.keyword))
    messages = [
        Message("system", "根据资料回答问题，没有依据时直接说明。"),
        Message("system", found.model_dump_json()),
        *(Message("user", earlier) for earlier in history.questions),
        Message("user", question.text),
    ]
    text = ""
    async for piece in run.stream(WRITER, messages):
        text += piece
        await run.publish(EventKind.TEXT_DELTA, {"text": piece})
    kept = [*history.questions, question.text][-_HISTORY:]
    await run.save_session(History(questions=kept))
    return Answer(text=text, sources=[item.id for item in found.items])


# 公告问答。
ASK = Application(
    name="notice.ask",
    permission="notice.use",
    input=Question,
    output=Answer,
    handler=answer,
    mode=Mode.INLINE,
    budget=Budget(wall_s=30, tool_calls=3, model_tokens=8000),
    tools=(SEARCH,),
    models=(WRITER,),
    session=History,
)
