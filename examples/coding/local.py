"""在本机启动编程 Agent 时使用的平台，模型服务由环境变量指定。

环境变量：`CODING_MODEL_URL`、`CODING_MODEL_KEY`，以及协议 `CODING_MODEL_PROTOCOL`，取值为
`openai`（默认）或 `anthropic`。备用模型使用同样的三个变量，前缀为 `CODING_FALLBACK_`，没有设置时
与主模型使用同一个服务。

以下变量由 dcode 读取，必须在启动进程之前设置：`DEEPAGENTS_HOME` 是用户记忆、Skill 与子 Agent 的
位置；`TAVILY_API_KEY` 用于网页搜索，没有设置时不提供这个工具。
"""

import os

from langchain_anthropic import ChatAnthropic
from openai import AsyncOpenAI
from pydantic import SecretStr

from agentweft.adapters.langchain_models import LangChainModel
from agentweft.adapters.openai_compatible import OpenAICompatibleModel
from agentweft.contracts import ModelClient, ModelRequest
from agentweft.kernel.services import Platform
from examples.coding.platform import build_platform


def anthropic_model(url: str, key: str) -> LangChainModel:
    """连接使用 Anthropic 协议的模型服务。

    Args:
        url: 服务地址。
        key: 密钥。

    Returns:
        模型服务。
    """

    def create(request: ModelRequest) -> ChatAnthropic:
        """根据请求创建模型。

        Args:
            request: 调用内容。

        Returns:
            模型。
        """
        return ChatAnthropic(
            model_name=request.model,
            max_tokens_to_sample=request.max_output_tokens,
            temperature=request.temperature,
            timeout=request.timeout_s,
            max_retries=0,
            stop=None,
            base_url=url,
            api_key=SecretStr(key),
            model_kwargs=dict(request.options),
        )

    return LangChainModel(create)


def _model_from_environment(prefix: str) -> ModelClient | None:
    """按环境变量连接模型服务。

    Args:
        prefix: 变量名前缀。

    Returns:
        模型服务；没有设置地址时为 None。
    """
    url, key = os.environ.get(f"{prefix}_URL"), os.environ.get(f"{prefix}_KEY", "none")
    if not url:
        return None
    if os.environ.get(f"{prefix}_PROTOCOL") == "anthropic":
        return anthropic_model(url, key)
    return OpenAICompatibleModel(AsyncOpenAI(base_url=url, api_key=key), structured="prompt")


def _platform_from_environment() -> Platform:
    """按环境变量装配平台，供命令行启动使用。

    Returns:
        平台装配结果。
    """
    primary = _model_from_environment("CODING_MODEL") or OpenAICompatibleModel(
        AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
    )
    return build_platform(primary, _model_from_environment("CODING_FALLBACK") or primary)


# 命令行使用的平台对象。
platform = _platform_from_environment()
