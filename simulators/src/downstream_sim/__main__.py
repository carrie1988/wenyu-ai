"""启动模拟器。同一个进程可以同时监听 Unix 套接字与本机端口，两者共用数据。"""

import argparse
import socket
from pathlib import Path

import uvicorn

from downstream_sim.app import create_app


def main() -> None:
    """解析参数并运行，直到收到终止信号。只允许本机访问。"""
    parser = argparse.ArgumentParser(prog="downstream_sim", description=__doc__)
    parser.add_argument("--uds", type=Path, required=True, help="Unix 套接字路径")
    parser.add_argument("--port", type=int, required=True, help="本机端口")
    options = parser.parse_args()

    local = socket.socket(socket.AF_UNIX)
    local.bind(str(options.uds))
    options.uds.chmod(0o600)
    network = socket.socket(socket.AF_INET)
    network.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    network.bind(("127.0.0.1", options.port))
    config = uvicorn.Config(create_app(), log_level="warning")
    uvicorn.Server(config).run(sockets=[local, network])


if __name__ == "__main__":
    main()
