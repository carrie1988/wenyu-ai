"""AgentWeft 接口的客户端：启动任务、续读事件、处理等待项。只使用公开接口，不依赖编程应用。"""

import json
import time
import uuid
from collections.abc import Iterator, Mapping
from typing import Any, cast

import httpx2
from httpx_sse import EventSource

# 事件连接中断后最多连续重试的次数。
_RECONNECTS = 10
# 重试的间隔，单位秒。
_RECONNECT_S = 1.0
# 读取事件的时限，单位秒；服务端会定时发送心跳。
_READ_S = 60.0


class ServiceError(RuntimeError):
    """服务拒绝了请求，或无法连接。

    Attributes:
        code: 错误码；无法连接时为 `unavailable`。
    """

    def __init__(self, code: str, message: str) -> None:
        """记录错误。

        Args:
            code: 错误码。
            message: 说明。
        """
        super().__init__(message)
        self.code = code


class RunClient:
    """操作长任务。

    Attributes:
        http: 已配置地址与凭据的 HTTP 客户端。
    """

    def __init__(self, http: httpx2.Client) -> None:
        """绑定 HTTP 客户端。

        Args:
            http: HTTP 客户端。
        """
        self.http = http

    def start(self, instance: str, data: Mapping[str, Any]) -> str:
        """启动任务。

        Args:
            instance: 应用实例。
            data: 应用输入。

        Returns:
            任务编号。
        """
        # 固定请求键，因此超时后重发不会启动两个任务。
        headers = {"Idempotency-Key": uuid.uuid4().hex}
        reply = self._send("POST", f"/v1/apps/{instance}/runs", {"input": data}, headers)
        return str(reply["run_id"])

    def view(self, run_id: str) -> dict[str, Any]:
        """查询任务。

        Args:
            run_id: 任务编号。

        Returns:
            状态、等待项、用量与结果。
        """
        return self._send("GET", f"/v1/runs/{run_id}")

    def answer(self, run_id: str, wait_id: str, value: Any) -> bool:
        """回答一个等待项。

        Args:
            run_id: 任务编号。
            wait_id: 等待编号。
            value: 回答。

        Returns:
            是否被接受；任务已经不再等待这一项时为 False。
        """
        try:
            self._send("POST", f"/v1/runs/{run_id}/inputs/{wait_id}", {"value": value})
        except ServiceError as error:
            if error.code != "conflict":
                raise
            return False
        return True

    def cancel(self, run_id: str) -> None:
        """取消任务。已经结束时不报错。

        Args:
            run_id: 任务编号。
        """
        try:
            self._send("POST", f"/v1/runs/{run_id}/cancel")
        except ServiceError as error:
            if error.code != "conflict":
                raise

    def events(self, run_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
        """依次取得任务的全部事件，直到任务结束。连接中断后从断开处续读。

        Args:
            run_id: 任务编号。

        Yields:
            事件类型与内容。

        Raises:
            ServiceError: 多次重试后仍无法连接。
        """
        last, failures = "0", 0
        while True:
            try:
                for kind, number, payload in self._subscribe(run_id, last):
                    last, failures = number, 0
                    yield kind, payload
                if self.view(run_id)["finished_at"]:
                    return
            except httpx2.TransportError as error:
                failures += 1
                if failures > _RECONNECTS:
                    raise ServiceError("unavailable", "与服务的连接中断") from error
                time.sleep(_RECONNECT_S)

    def _subscribe(self, run_id: str, last: str) -> Iterator[tuple[str, str, dict[str, Any]]]:
        """订阅一次事件。

        Args:
            run_id: 任务编号。
            last: 已收到的最后一个序号。

        Yields:
            事件类型、序号与内容。
        """
        headers = {"Last-Event-ID": last}
        path = f"/v1/runs/{run_id}/events"
        with self.http.stream("GET", path, headers=headers, timeout=_READ_S) as response:
            _check(response)
            # httpx_sse 的类型声明针对 httpx，httpx2 的响应对象与它兼容。
            for event in EventSource(cast(Any, response)).iter_sse():
                # 服务空闲时发送的心跳没有内容。
                if event.data:
                    yield event.event, event.id, json.loads(event.data)

    def _send(
        self, method: str, path: str, body: Any = None, headers: Mapping[str, str] | None = None
    ) -> dict[str, Any]:
        """发送请求。

        Args:
            method: HTTP 方法。
            path: 路径。
            body: JSON 请求体。
            headers: 附加请求头。

        Returns:
            JSON 响应；没有内容时为空。

        Raises:
            ServiceError: 服务拒绝了请求，或无法连接。
        """
        try:
            response = self.http.request(method, path, json=body, headers=headers)
        except httpx2.TransportError as error:
            raise ServiceError("unavailable", f"无法连接服务: {error}") from error
        _check(response)
        return cast(dict[str, Any], response.json()) if response.content else {}


def _check(response: httpx2.Response) -> None:
    """确认请求成功。

    Args:
        response: 响应。

    Raises:
        ServiceError: 服务返回了错误。
    """
    if response.is_success:
        return
    response.read()
    try:
        error = response.json()["error"]
        raise ServiceError(error["code"], error["message"])
    except (ValueError, KeyError, TypeError):
        raise ServiceError("internal", f"服务返回 HTTP {response.status_code}") from None
