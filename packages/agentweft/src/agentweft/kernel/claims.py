"""给领取编号，使应答丢失的领取可以取回。"""

import uuid
from collections.abc import Awaitable, Callable


class Claims:
    """依次发出领取，同一时间只能有一次。

    领取可能已经提交，应答却因为超时或断连没有送达。执行者若当作没有领到，对象就要等租约到期；
    写动作还会被误认为已经发出而结果不明。因此没有得到应答时沿用原编号，由数据库返回同一个对象。
    """

    def __init__(self, name: str) -> None:
        """创建领取记录。

        Args:
            name: 执行者名称，作为编号的前缀，便于排障。
        """
        self._name = name
        self._unanswered: str | None = None

    async def ask[T](self, claim: Callable[[str, bool], Awaitable[T]]) -> T:
        """领取一次。

        Args:
            claim: 领取函数，参数为领取编号，以及是否沿用上一次的编号。

        Returns:
            领取函数的结果。
        """
        repeated = self._unanswered is not None
        self._unanswered = self._unanswered or f"{self._name}#{uuid.uuid4().hex[:12]}"
        answer = await claim(self._unanswered, repeated)
        self._unanswered = None
        return answer
