"""启动模拟器。同一个进程可以同时监听 Unix 套接字与网络端口，两者共用数据。"""

import argparse
import socket
from pathlib import Path

import uvicorn

from downstream_sim.app import create_app


def main() -> None:
    """解析参数并运行，直到收到终止信号。默认只允许本机访问。"""
    parser = argparse.ArgumentParser(prog="downstream_sim", description=__doc__)
    parser.add_argument("--uds", type=Path, default=None, help="同时监听 Unix 套接字")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，在容器中设为 0.0.0.0")
    parser.add_argument("--port", type=int, required=True, help="监听端口")
    options = parser.parse_args()

    network = socket.create_server((options.host, options.port))
    listeners = [network, *([_unix_listener(options.uds)] if options.uds else [])]
    config = uvicorn.Config(create_app(options.host), log_level="warning")
    uvicorn.Server(config).run(sockets=listeners)


def _unix_listener(path: Path) -> socket.socket:
    """监听一个只有本人可以访问的 Unix 套接字。

    Args:
        path: 套接字路径，必须尚不存在。

    Returns:
        已绑定的套接字。
    """
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(path))
    path.chmod(0o600)
    return listener


if __name__ == "__main__":
    main()
