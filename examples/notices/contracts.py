"""公告示例的声明：数据模型、工具、写动作与模型角色。不包含任何实现。"""

from pydantic import BaseModel, Field

from agentweft.contracts import Action, ApprovalMode, ApprovalPolicy, ModelRole, Tool


# 文章查询条件。
class ArticleQuery(BaseModel):
    # 关键词；为空时返回全部。
    keyword: str = Field(default="", description="标题或正文中的关键词")


# 一篇文章。
class Article(BaseModel):
    # 文章编号，用于引用。
    id: str
    # 标题。
    title: str
    # 正文。
    text: str


# 查询结果。
class Articles(BaseModel):
    # 命中的文章。
    items: list[Article]


# 规定查询条件。
class RuleQuery(BaseModel):
    # 关键词；为空时返回全部。
    keyword: str = Field(default="", description="规定中的关键词")


# 一条管理规定。
class Rule(BaseModel):
    # 规定编号，用于引用。
    id: str
    # 内容。
    text: str


# 规定查询结果。
class Rules(BaseModel):
    # 命中的规定。
    items: list[Rule]


# 一份公告。
class Notice(BaseModel):
    # 标题。
    title: str = Field(max_length=100, description="公告标题")
    # 正文。
    body: str = Field(max_length=2000, description="公告正文")


# 发布回执，只能由下游返回。
class Published(BaseModel):
    # 下游的记录编号。
    record_id: str


# 查询文章。模型可以看到全部声明字段。
SEARCH = Tool(
    name="articles.search.v1",
    permission="articles.read",
    input=ArticleQuery,
    output=Articles,
    timeout_s=5,
    model_view=lambda found: found,
    max_concurrency=20,
    description="按关键词查找内部文章",
)

# 查询公告管理规定，由 MCP 服务提供。
RULES = Tool(
    name="rules.search.v1",
    permission="rules.read",
    input=RuleQuery,
    output=Rules,
    timeout_s=10,
    model_view=lambda found: found,
    max_concurrency=10,
    description="按关键词查找公告管理规定",
)

# 发布公告。同一标题视为同一意图，不会重复发布；默认需要审批。
PUBLISH = Action(
    name="notice.publish.v1",
    permission="notice.publish",
    input=Notice,
    receipt=Published,
    business_key=lambda notice: notice.title,
    approval=ApprovalPolicy(ApprovalMode.ROLE, role="notice.approve", ttl_s=86_400),
    description="提交一份公告，审批通过后发布",
)

# 撰写公告与回答问题使用的模型。
WRITER = ModelRole(name="writer", max_output_tokens=1024, temperature=0)
