"""评测命令行。

用法:
    python -m agentweft_eval freeze 模块:套件 目录
    python -m agentweft_eval run 模块:套件 目录
    python -m agentweft_eval report 模块:套件 目录
    python -m agentweft_eval consistency 目录 判分器 判分器
    python -m agentweft_eval publish 目录

`publish` 把分数写回 Langfuse，地址与项目密钥来自环境变量 `LANGFUSE_HOST`、
`LANGFUSE_PUBLIC_KEY` 与 `LANGFUSE_SECRET_KEY`；`LANGFUSE_TRACING_ENVIRONMENT` 是链路所在的环境，
默认 `default`。

`report` 的退出码：0 通过，1 不通过，2 待验证；其他命令成功为 0。无法执行时为 3。
"""

import argparse
import asyncio
import importlib
import os
import sys
import traceback
from pathlib import Path

import httpx2
import langsmith

from agentweft_eval.errors import EvaluationError
from agentweft_eval.evidence import Evidence
from agentweft_eval.files import read_model, write_model, write_text
from agentweft_eval.langfuse import publish_scores
from agentweft_eval.rendering import render
from agentweft_eval.report import Report, consistency, grade
from agentweft_eval.runner import run
from agentweft_eval.suite import Suite
from agentweft_eval.verdict import Decision, undecidable

# 各结论的退出码，供持续集成判断。
EXIT_CODES = {Decision.PASS: 0, Decision.FAIL: 1, Decision.INCONCLUSIVE: 2}


def load_suite(reference: str) -> Suite:
    """导入评测套件。

    Args:
        reference: `模块:对象`。

    Returns:
        评测套件。

    Raises:
        EvaluationError: 找不到，或不是评测套件。
    """
    module, _, name = reference.partition(":")
    try:
        suite = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise EvaluationError("suite_not_found", f"无法导入 {reference}: {error}") from error
    if not isinstance(suite, Suite):
        raise EvaluationError("suite_not_found", f"{reference} 不是评测套件")
    return suite


def _parser() -> argparse.ArgumentParser:
    """定义命令行参数。

    Returns:
        参数解析器。
    """
    parser = argparse.ArgumentParser(prog="agentweft-eval", description="AgentWeft 离线评测")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("freeze", "冻结计划，之后判据与数据集不能再改"),
        ("run", "执行还没有完成的用例，可以重复运行"),
        ("report", "判分并得出结论"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("suite", help="评测套件，格式为 模块:对象")
        command.add_argument("directory", type=Path, help="证据目录")
    command = commands.add_parser("consistency", help="比较两个判分器是否一致")
    command.add_argument("directory", type=Path, help="证据目录")
    command.add_argument("first", help="判分器编号")
    command.add_argument("second", help="判分器编号")
    command = commands.add_parser("publish", help="把分数写回 Langfuse 的对应链路")
    command.add_argument("directory", type=Path, help="证据目录，须已生成报告")
    return parser


async def publish(report: Report) -> int:
    """把分数写回环境变量指定的 Langfuse 项目。

    Args:
        report: 报告。

    Returns:
        写入的分数个数。

    Raises:
        EvaluationError: 缺少环境变量，或写入失败。
    """
    names = ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
    host, public, secret = (os.environ.get(name, "") for name in names)
    if not (host and public and secret):
        raise EvaluationError("langfuse_missing", f"缺少环境变量，需要 {'、'.join(names)}")
    async with httpx2.AsyncClient(base_url=host, auth=(public, secret)) as client:
        environment = os.environ.get("LANGFUSE_TRACING_ENVIRONMENT", "default")
        return await publish_scores(report, client, environment)


def execute(arguments: argparse.Namespace) -> int:
    """执行一个命令。

    Args:
        arguments: 命令行参数。

    Returns:
        退出码。
    """
    evidence = Evidence(arguments.directory)
    report_path = arguments.directory / "report.json"
    match arguments.command:
        case "freeze":
            plan = load_suite(arguments.suite).plan()
            evidence.freeze(plan)
            print(f"已冻结 {plan.digest}，共 {len(plan.slots())} 次执行")
            for finding in undecidable(plan):
                print(f"注意：判据 {finding.criterion} 的用例太少，新旧完全一致也不能通过")
        case "run":
            count = asyncio.run(run(load_suite(arguments.suite), evidence))
            print(f"本次执行 {count} 次")
        case "report":
            report = asyncio.run(grade(load_suite(arguments.suite), evidence))
            write_model(report_path, report)
            write_text(arguments.directory / "report.md", render(report))
            print(render(report))
            return EXIT_CODES[report.verdict.decision]
        case "consistency":
            result = consistency(read_model(report_path, Report), arguments.first, arguments.second)
            print(result.model_dump_json(indent=2))
        case "publish":
            count = asyncio.run(publish(read_model(report_path, Report)))
            print(f"已写回 {count} 个分数")
    return 0


def main() -> None:
    """命令行入口。

    Raises:
        SystemExit: 始终抛出，携带退出码。
    """
    # 评测内容含业务正文，不得上报到公有云。
    langsmith.configure(enabled=False)
    try:
        code = execute(_parser().parse_args())
    except EvaluationError as error:
        print(f"{error.code}: {error}", file=sys.stderr)
        code = 3
    except SystemExit as stop:
        # 参数写错时 argparse 退出码为 2，会被误认为“待验证”。
        code = 3 if stop.code else 0
    except Exception:
        # 未处理的异常退出码为 1，会被误认为“不通过”。
        traceback.print_exc()
        code = 3
    raise SystemExit(code)


if __name__ == "__main__":
    main()
