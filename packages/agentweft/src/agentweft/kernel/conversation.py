"""一次执行使用的会话。读取时记住版本，保存时核对。"""

from uuid import UUID

from pydantic import BaseModel

from agentweft.contracts import AgentWeftError, ErrorCode, Phase
from agentweft.kernel.errors import MisuseError
from agentweft.kernel.tools import Caller
from agentweft.storage.sessions import SessionStore


class Conversation:
    """绑定到当前主体与应用实例的会话。

    Attributes:
        store: 会话存取。
        caller: 调用方。
        session_id: 会话编号；请求没有带会话时为 None。
    """

    def __init__(self, store: SessionStore, caller: Caller, session_id: UUID | None) -> None:
        """绑定会话，不访问数据库。

        Args:
            store: 会话存取。
            caller: 调用方。
            session_id: 会话编号。
        """
        self.store = store
        self.caller = caller
        self.session_id = session_id
        self._version: int | None = None

    async def load[S: BaseModel](self, model: type[S]) -> S:
        """读取状态，并记住版本。

        Args:
            model: 会话模型。

        Returns:
            会话状态；新会话返回模型默认值。
        """
        self._version, state = await self.store.load(
            self.caller.principal, self.caller.instance.instance_id, self._require_id()
        )
        return model.model_validate(state)

    async def save(self, state: BaseModel) -> None:
        """保存状态。

        Args:
            state: 新状态。

        Raises:
            AgentWeftError: 读取之后已被其他请求修改。
            MisuseError: 保存前没有读取。
        """
        if self._version is None:
            raise MisuseError("保存会话前必须先用 load_session 读取")
        self._version = await self.store.save(
            self.caller.principal,
            self.caller.instance.instance_id,
            self._require_id(),
            self._version,
            state.model_dump(mode="json"),
        )

    def _require_id(self) -> UUID:
        """取得会话编号。

        Returns:
            会话编号。

        Raises:
            AgentWeftError: 请求没有带会话编号。
        """
        if self.session_id is None:
            raise AgentWeftError(ErrorCode.INVALID_INPUT, "缺少 session_id", phase=Phase.ADMISSION)
        return self.session_id
