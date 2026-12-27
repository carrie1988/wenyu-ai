"""契约的错误用法。每个标记行都必须被类型检查拒绝，由 test_typing.py 核对。"""

from agentweft.contracts import Run
from examples.notices.contracts import PUBLISH, SEARCH, ArticleQuery, Notice, Published


async def archive(receipt: Published) -> None:
    """只接受下游回执的后续步骤。

    Args:
        receipt: 发布回执。
    """


async def misuse(run: Run, agent_text: str, notice: Notice) -> None:
    """依次写出原流程中出现过的错误。

    Args:
        run: 运行接口。
        agent_text: 上游 Agent 输出的自由文本。
        notice: 公告。
    """
    # 用自由文本代替下游回执。
    await archive(agent_text)  # 错误: arg-type
    # 把公告当作回执传给后续步骤。
    await archive(notice)  # 错误: arg-type
    # 把查询结果当作公告提交。
    await run.propose(PUBLISH, await run.call(SEARCH, ArticleQuery()))  # 错误: misc
    # 把写动作当作只读工具直接调用。
    await run.call(PUBLISH, notice)  # 错误: arg-type
    # 把提案凭证当作回执使用。
    ticket = await run.propose(PUBLISH, notice)
    await archive(ticket)  # 错误: arg-type
