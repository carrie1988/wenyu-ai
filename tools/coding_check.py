"""检查编程 Worker 环境：启动 dcode 并完成 ACP 初始化握手。不创建会话，也不调用模型。"""

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

# 编程 Worker 的可执行文件目录。
WORKER_BIN = Path(__file__).resolve().parents[1] / "workers" / "coding" / ".venv" / "bin"
# 握手的最长等待时间，单位秒。
TIMEOUT_S = 40


def handshake() -> dict[str, object]:
    """启动 `dcode --acp`，发送初始化请求并读取响应。

    使用临时 HOME，不读取也不修改开发者自己的 dcode 配置。

    Returns:
        初始化结果。

    Raises:
        RuntimeError: 超时、进程提前退出或返回错误。
    """
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": 1, "clientCapabilities": {}},
    }
    with tempfile.TemporaryDirectory(prefix="aw-dcode-") as home:
        # 模型名与密钥只为通过启动检查，握手不会使用。
        environment = {**os.environ, "HOME": home, "OPENAI_API_KEY": "unused"}
        process = subprocess.Popen(
            [WORKER_BIN / "dcode", "--acp", "--model", "openai:unused"],
            cwd=home,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # 到时仍无响应就结束进程，让下面的读取返回。
        watchdog = threading.Timer(TIMEOUT_S, process.kill)
        watchdog.start()
        try:
            return _exchange(process, json.dumps(request))
        finally:
            watchdog.cancel()
            process.kill()
            process.wait()


def _exchange(process: subprocess.Popen[str], request: str) -> dict[str, object]:
    """发送请求并读到对应响应。读取期间保持标准输入打开，否则 dcode 会直接退出。

    Args:
        process: 已启动的 dcode。
        request: 单行 JSON-RPC 请求。

    Returns:
        响应中的结果。

    Raises:
        RuntimeError: 进程退出前没有响应，或返回错误。
    """
    assert process.stdin and process.stdout and process.stderr
    process.stdin.write(request + "\n")
    process.stdin.flush()
    for line in process.stdout:
        if line.startswith("{") and (message := json.loads(line)).get("id") == 1:
            if "result" in message:
                return dict(message["result"])
            raise RuntimeError(f"初始化失败: {message}")
    raise RuntimeError(f"没有收到响应: {process.stderr.read()[-800:]}")


def main() -> int:
    """执行握手并输出协议版本与能力。

    Returns:
        退出码，成功为 0。
    """
    result = handshake()
    print("ACP 握手成功，协议版本", result.get("protocolVersion"))
    print("能力", json.dumps(result.get("agentCapabilities"), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
