"""真实模型适配层：唯一直接使用 openai SDK 的模块。

职责只有两件：
- 把内部 ``Message`` / 工具定义转成 OpenAI 兼容的 Chat Completions 请求；
- 把响应转回内部动作 ``FinalAnswer`` / ``ToolCallBatch``，并把 SDK 异常翻译成本项目的模型错误。

重试策略由 Runtime 统一实现（SDK 自带重试被关闭）：本模块不做 sleep，也不读取 `.env`；
配置统一来自 ``Settings``（见 config.py）。
"""

from __future__ import annotations

import json
from typing import Any, Sequence

import openai

from .config import Settings
from .errors import (
    ModelConfigError,
    ModelError,
    ModelFormatError,
    ModelRateLimitError,
    ModelRequestError,
    ModelResponseError,
    ModelServiceError,
    ModelTimeoutError,
)
from .types import FinalAnswer, Message, ModelAction, ToolCall, ToolCallBatch


def _to_api_message(message: Message) -> dict[str, Any]:
    """内部 Message -> Chat Completions message。"""
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
        }
    if message.role == "assistant" and message.tool_calls:
        payload: dict[str, Any] = {
            "role": "assistant",
            "content": message.content or None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ],
        }
        # deepseek-reasoner 在工具循环内要求把 reasoning_content 原样回传；
        # 它只存在于本次 Run 的内存消息里，不会持久化。
        if message.reasoning:
            payload["reasoning_content"] = message.reasoning
        return payload
    payload = {"role": message.role, "content": message.content}
    if message.role == "assistant" and message.reasoning:
        payload["reasoning_content"] = message.reasoning
    return payload


def _to_api_tools(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """注册表的工具定义 -> Chat Completions 的 function tools。

    只发送名称、描述、参数 Schema；模型看不到工具实现代码。
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }
        for tool in tools
    ]


def _parse_tool_call(item: Any) -> ToolCall:
    function = getattr(item, "function", None)
    raw_arguments = getattr(function, "arguments", None)
    try:
        arguments: Any = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError):
        # 参数不是合法 JSON 时不在这里抛错：原样交给 Runtime 的参数校验，
        # 由它把结构化错误反馈给模型（并照常消耗一轮）。
        arguments = raw_arguments
    return ToolCall(
        id=getattr(item, "id", None) or "",
        name=getattr(function, "name", None) or "",
        arguments=arguments,
    )


def _reasoning_of(message: Any) -> str | None:
    reasoning = getattr(message, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    return None


def _parse_action(message: Any) -> ModelAction:
    tool_calls = getattr(message, "tool_calls", None) or []
    reasoning = _reasoning_of(message)
    content = getattr(message, "content", None)

    if tool_calls:
        decision = content.strip() if isinstance(content, str) and content.strip() else None
        return ToolCallBatch(
            calls=tuple(_parse_tool_call(item) for item in tool_calls),
            decision=decision,
            reasoning=reasoning,
        )
    if isinstance(content, str) and content.strip():
        return FinalAnswer(content, reasoning=reasoning)
    raise ModelFormatError("模型响应既没有最终答复内容，也没有工具调用")


def translate_openai_error(exc: Exception) -> ModelError:
    """把 openai SDK 的异常翻译成本项目的模型错误，不包含请求头或 API Key。"""
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return ModelConfigError("模型 API Key 无效或没有权限，请检查 .env 中的 DEEPSEEK_API_KEY")
    if isinstance(exc, openai.APITimeoutError):
        return ModelTimeoutError("调用模型超时（可增大 MODEL_TIMEOUT_SECONDS）")
    if isinstance(exc, openai.RateLimitError):
        return ModelRateLimitError("模型服务限流（HTTP 429）")
    if isinstance(exc, openai.APIConnectionError):
        return ModelServiceError("无法连接模型服务（请检查网络或 DEEPSEEK_BASE_URL）")
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", None)
        if status in (401, 403):
            return ModelConfigError("模型 API Key 无效或没有权限，请检查 .env 中的 DEEPSEEK_API_KEY")
        if status == 429:
            return ModelRateLimitError("模型服务限流（HTTP 429）")
        if isinstance(status, int) and status >= 500:
            return ModelServiceError(f"模型服务暂时不可用（HTTP {status}）")
        return ModelRequestError(f"模型请求被拒绝（HTTP {status}）")
    if isinstance(exc, openai.APIError):
        return ModelServiceError(f"调用模型服务失败：{type(exc).__name__}")
    return ModelServiceError(f"调用模型服务失败：{type(exc).__name__}")


class DeepSeekModel:
    """``ModelClient`` 的真实实现：DeepSeek / OpenAI 兼容 Chat Completions API。"""

    def __init__(
        self,
        client: Any,
        *,
        model: str = "deepseek-chat",
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> None:
        """``client`` 是与 ``openai.OpenAI`` 兼容的对象；测试时可注入假 client。"""
        self._client = client
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    @classmethod
    def from_settings(cls, settings: Settings) -> "DeepSeekModel":
        """用已经由 python-dotenv 读进 Settings 的配置创建客户端。"""
        api_key = settings.api_key.strip()
        if not api_key:
            raise ModelConfigError(
                "缺少模型 API Key：请在 .env 中填写 DEEPSEEK_API_KEY（可参考 .env.example）。"
            )
        # 关闭 SDK 自带重试：重试策略由 Runtime 统一实现，避免双重放大。
        client = openai.OpenAI(
            api_key=api_key,
            base_url=settings.base_url,
            timeout=settings.model_timeout_seconds,
            max_retries=0,
        )
        return cls(
            client,
            model=settings.model,
            temperature=settings.temperature,
            max_output_tokens=settings.max_output_tokens,
        )

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> ModelAction:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [_to_api_message(message) for message in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        if tools:
            request["tools"] = _to_api_tools(tools)
            request["tool_choice"] = "auto"

        try:
            response = self._client.chat.completions.create(**request)
        except openai.OpenAIError as exc:
            raise translate_openai_error(exc) from exc

        try:
            message = response.choices[0].message
        except (AttributeError, IndexError, TypeError) as exc:
            raise ModelFormatError("模型响应缺少 choices[0].message") from exc
        return _parse_action(message)


__all__ = [
    "DeepSeekModel",
    "ModelConfigError",
    "ModelFormatError",
    "ModelResponseError",
    "translate_openai_error",
]
