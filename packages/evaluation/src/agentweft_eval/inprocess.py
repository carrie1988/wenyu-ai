"""在评测进程内执行被测应用，不需要启动服务。能采集执行步骤，适合开发期间反复评测。"""

import asyncio
from collections.abc import Sequence
from uuid import uuid4

from agentweft.contracts import AgentWeftError, Principal
from agentweft.kernel.publication import InstanceEntry
from agentweft.kernel.services import Platform
from agentweft.testing import Bench
from agentweft_eval.dataset import Case
from agentweft_eval.errors import EvaluationError
from agentweft_eval.tracing import StepRecorder
from agentweft_eval.trials import Answer, Response


class BenchTarget:
    """直接执行一个短请求应用，不需要数据库。每个用例使用新的会话。

    Attributes:
        platform: 平台装配，其中的下游与模型决定了评测的是模拟环境还是真实环境。
        entries: 应用实例。
        instance_id: 被测的应用实例编号。
        principal: 发起人，按它的权限执行。
    """

    def __init__(
        self,
        platform: Platform,
        entries: Sequence[InstanceEntry],
        instance_id: str,
        principal: Principal,
    ) -> None:
        """绑定应用实例，并开始采集步骤与工具参数。

        Args:
            platform: 平台装配。
            entries: 应用实例，通常来自 `load_instances`。
            instance_id: 被测的应用实例编号。
            principal: 发起人。
        """
        self.platform = platform
        self.entries = entries
        self.instance_id = instance_id
        self.principal = principal
        self._recorder = StepRecorder()
        self._recorder.observe(platform.catalog)
        self._bench: Bench | None = None
        self._starting = asyncio.Lock()

    async def ask(self, case: Case, key: str) -> Response:
        """执行一个用例。

        Args:
            case: 用例。
            key: 稳定标识，本实现不使用。

        Returns:
            带有步骤与用量的响应。

        Raises:
            EvaluationError: 用例输入不是对象。
        """
        if not isinstance(case.input, dict):
            raise EvaluationError("dataset_invalid", "应用的输入必须是 JSON 对象")
        bench = await self._started()
        with self._recorder.record() as recording:
            try:
                outcome = await bench.invoke(
                    self.instance_id, case.input, self.principal, session_id=uuid4()
                )
                answer = Answer(output=outcome.output.model_dump(mode="json"))
                response = Response("completed", answer)
            except AgentWeftError as error:
                answer = Answer(error={"code": error.code.value, "message": str(error)})
                response = Response("system_error", answer)
        return recording.attach(response)

    async def _started(self) -> Bench:
        """取得测试台，首次调用时创建。

        Returns:
            测试台。
        """
        async with self._starting:
            if self._bench is None:
                self._bench = await Bench.create(self.platform, self.entries)
            return self._bench
