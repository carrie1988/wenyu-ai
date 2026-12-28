"""把判分结果写回 Langfuse，在监控平台上可以从低分直接看到当时的完整链路。

只写分数与说明，不写问题、回答和标注。报告仍以证据目录为准，写回失败不影响结论。
"""

import asyncio
from collections.abc import Iterator

import httpx2
from pydantic import JsonValue

from agentweft_eval.digest import content_digest
from agentweft_eval.errors import EvaluationError
from agentweft_eval.report import Report

# 写入一个分数的接口，见 Langfuse 公开接口文档。
_PATH = "/api/public/scores"
# 同时发送的请求数。
_CONCURRENCY = 8


async def publish_scores(report: Report, client: httpx2.AsyncClient, environment: str) -> int:
    """写回全部有链路编号的分数。编号由计划与位置得出，重复执行会更新而不会重复。

    Args:
        report: 报告。
        client: 指向 Langfuse 的客户端，已带项目的公钥与私钥。
        environment: 环境名称，要与被测系统的链路相同，否则按环境筛选时看不到分数。

    Returns:
        写入的分数个数。

    Raises:
        EvaluationError: 没有连上，或 Langfuse 拒绝写入。
    """
    gate = asyncio.Semaphore(_CONCURRENCY)

    async def send(body: dict[str, JsonValue]) -> None:
        """写入一个分数。"""
        async with gate:
            try:
                reply = await client.post(_PATH, json=body)
            except httpx2.HTTPError as error:
                raise EvaluationError(
                    "langfuse_unavailable", f"没有连上 Langfuse: {type(error).__name__}"
                ) from error
        if not reply.is_success:
            raise EvaluationError(
                "langfuse_rejected", f"Langfuse 拒绝写入分数，状态码 {reply.status_code}"
            )

    bodies = [{**body, "environment": environment} for body in _scores(report)]
    await asyncio.gather(*map(send, bodies))
    return len(bodies)


def _scores(report: Report) -> Iterator[dict[str, JsonValue]]:
    """把分数转换成 Langfuse 的格式。

    Args:
        report: 报告。

    Yields:
        请求正文。没有链路编号的执行无法对应到链路，跳过。
    """
    for trial in report.trials:
        if trial.trace_id is None or trial.started_at is None:
            continue
        for score in trial.scores:
            name = f"{score.grader_id}.{score.name}"
            yield {
                "id": content_digest([trial.plan_digest, trial.slot.slot, name]),
                # 编号与时刻都相同，Langfuse 才会更新已有的分数。
                "timestamp": trial.started_at.isoformat(),
                "traceId": trial.trace_id,
                "name": name,
                "value": float(score.value),
                "dataType": "BOOLEAN" if isinstance(score.value, bool) else "NUMERIC",
                "comment": score.note,
                "metadata": {
                    "evaluation": report.plan.name,
                    "arm": trial.slot.arm_id,
                    "item": trial.slot.item_id,
                },
            }
