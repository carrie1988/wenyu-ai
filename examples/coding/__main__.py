"""编程 Agent 的命令行，通过接口使用已经启动的服务。

    python -m examples.coding chat              对话
    python -m examples.coding exec "修复测试"    执行一轮后退出，结果以 JSON 输出
    python -m examples.coding attach 任务编号    查看或继续处理一个任务
    python -m examples.coding undo 任务编号      撤销一个任务的修改

`exec` 的退出码：0 完成；1 没有完成或检查没有通过；2 需要人工处理；3 服务或沙箱不可用；4 内部错误。
"""

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx2
from rich.console import Console

from examples.coding.client import RunClient, ServiceError
from examples.coding.display import Display
from examples.coding.terminal import APPROVALS, Approver, Conversation, Memory

# 表示服务或沙箱不可用的错误码。
_NOT_READY = frozenset({"unavailable", "unauthenticated", "forbidden", "disabled", "unsupported"})
# 每百万令牌的计价单位。
_MILLION = 1_000_000


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行。

    Args:
        argv: 参数；None 表示使用进程的参数。

    Returns:
        解析结果。
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--server", default=os.environ.get("CODING_SERVER", "http://127.0.0.1:8720")
    )
    common.add_argument("--socket", default=os.environ.get("CODING_SOCKET"), help="Unix 套接字")
    common.add_argument("--token", default=os.environ.get("CODING_TOKEN", "alice"))
    common.add_argument("-w", "--workspace", default=".", help="工作区，相对服务端允许的根目录")
    common.add_argument("-d", "--directory", default=".", help="工作目录，相对工作区")
    common.add_argument("--state", type=Path, default=Path.home() / ".agentweft" / "coding-client")
    parser = argparse.ArgumentParser(prog="python -m examples.coding", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    chat = commands.add_parser("chat", parents=[common], help="对话")
    chat.add_argument("--resume", action="store_true", help="接着上次的对话继续")
    execute = commands.add_parser("exec", parents=[common], help="执行一轮后退出")
    execute.add_argument("text", help="要求")
    execute.add_argument("--continues", help="接着哪个任务继续")
    execute.add_argument("--rubric", help="完成标准，由评审模型逐条核对")
    execute.add_argument("--prices", type=float, nargs=2, metavar=("输入", "输出"))
    for item, default in ((chat, "ask"), (execute, "auto")):
        item.add_argument("--approvals", choices=APPROVALS, default=default)
    for name, title in (("attach", "查看或继续处理一个任务"), ("undo", "撤销一个任务的修改")):
        commands.add_parser(name, parents=[common], help=title).add_argument("run_id")
    return parser.parse_args(argv)


def execute(
    conversation: Conversation, text: str, continues: str | None, rubric: str | None = None
) -> dict[str, Any]:
    """执行一轮任务，不询问用户。需要审批时停下，任务保持等待，可以用 `attach` 处理。

    Args:
        conversation: 对话。
        text: 要求。
        continues: 接着哪个任务继续。
        rubric: 完成标准；None 表示不评审。

    Returns:
        摘要，`status` 为 completed、failed、cancelled 或 needs_human。
    """
    client, display = conversation.client, conversation.display
    task = {**conversation.workspace, "text": text, "approvals": conversation.approvals}
    run_id = client.start("coding", {**task, "continues": continues, "rubric": rubric})
    view: dict[str, Any] = {}
    for kind, payload in client.events(run_id):
        display.event(kind, payload)
        if kind == "run.waiting" and (view := client.view(run_id))["waits"]:
            break
    else:
        view = client.view(run_id)
    output = view["output"] or {}
    states = {"succeeded": "completed", "waiting": "needs_human"}
    return {
        "status": states.get(view["state"], view["state"]),
        "run_id": run_id,
        "final_answer": output.get("reply"),
        "changed_paths": [item["path"] for item in output.get("changed", [])],
        "commands": output.get("commands", []),
        "verification": output.get("verification"),
        "grade": output.get("grade"),
        "approvals": [item["detail"]["request"] for item in view["waits"]],
        "usage": view["usage"],
        "error": view["error"],
    }


def exit_code(summary: dict[str, Any]) -> int:
    """由摘要得出退出码。

    Args:
        summary: `execute` 的结果。

    Returns:
        退出码，含义见模块说明。
    """
    if summary["status"] == "needs_human":
        return 2
    if summary["status"] == "completed":
        satisfied = summary["grade"] is None or summary["grade"]["result"] == "satisfied"
        return 0 if satisfied and summary["verification"]["status"] != "failed" else 1
    code = (summary["error"] or {}).get("code")
    return 3 if code in _NOT_READY else 4 if code == "internal" else 1


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数；None 表示使用进程的参数。

    Returns:
        退出码。
    """
    options = _arguments(argv)
    headless = options.command == "exec"
    transport = httpx2.HTTPTransport(uds=options.socket) if options.socket else None
    name = f"{options.server}|{options.socket}|{options.workspace}"
    memory = Memory.load(options.state / f"{hashlib.sha256(name.encode()).hexdigest()[:16]}.json")
    with httpx2.Client(
        base_url=options.server,
        transport=transport,
        headers={"Authorization": f"Bearer {options.token}"},
        timeout=30,
    ) as http:
        conversation = Conversation(
            client=RunClient(http),
            approver=Approver(Display(Console(stderr=headless)), memory, input),
            workspace={"workspace": options.workspace, "directory": options.directory},
            approvals=getattr(options, "approvals", "ask"),
        )
        try:
            return _run(conversation, options)
        except ServiceError as error:
            print(f"{error.code}: {error}", file=sys.stderr)
            return 3 if error.code in _NOT_READY else 4 if error.code == "internal" else 1


def _run(conversation: Conversation, options: argparse.Namespace) -> int:
    """执行一条子命令。

    Args:
        conversation: 对话。
        options: 命令行参数。

    Returns:
        退出码。
    """
    if options.command == "chat":
        if not options.resume:
            conversation.memory.last_run = None
        conversation.chat()
        return 0
    if options.command == "exec":
        summary = execute(conversation, options.text, options.continues, options.rubric)
        if options.prices and summary["usage"]:
            counts = (summary["usage"]["input_tokens"], summary["usage"]["output_tokens"])
            spent = sum(count * price for count, price in zip(counts, options.prices, strict=True))
            summary["cost"] = round(spent / _MILLION, 6)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return exit_code(summary)
    if options.command == "attach":
        return 0 if conversation.follow(options.run_id)["state"] == "succeeded" else 1
    return 0 if conversation.undo(options.run_id)["state"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
