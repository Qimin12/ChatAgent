"""领域异常。

Runtime 只依赖这里定义的异常类型，不依赖具体的模型 SDK 或工具实现。
这样换模型、换工具时，重试与降级策略都不需要改动。
"""

from __future__ import annotations

from typing import ClassVar


class ChatAgentError(Exception):
    """ChatAgent 所有自定义异常的基类。"""


class SettingsError(ChatAgentError):
    """`.env` 配置无法解析或取值不合法。"""


class ModelError(ChatAgentError):
    """调用模型失败。retryable 表示是否值得有限次重试。"""

    retryable: ClassVar[bool] = False


class ModelConfigError(ModelError):
    """模型配置问题（例如缺少或无效的 API Key）：直接报告，绝不重试。"""


class ModelTimeoutError(ModelError):
    """模型请求超时（可重试）。"""

    retryable = True


class ModelRateLimitError(ModelError):
    """模型服务限流（可重试）。"""

    retryable = True


class ModelServiceError(ModelError):
    """模型服务临时不可用，例如连接失败、HTTP 5xx（可重试）。"""

    retryable = True


class ModelRequestError(ModelError):
    """模型拒绝了这个请求（其他 4xx，不可重试）。"""


class ModelFormatError(ModelError):
    """模型响应无法转换为内部动作。

    与其它模型错误不同：它不终止 Run，而是把错误反馈给模型并消耗一轮，
    让模型有机会重新给出最终答复或合法的工具调用。
    """


# 旧名字的兼容别名，新代码统一使用 ModelFormatError。
ModelResponseError = ModelFormatError


class ToolError(ChatAgentError):
    """工具业务失败。消息可以安全地反馈给模型。"""


class ToolTimeoutError(ToolError):
    """工具执行超过允许的时间。"""


class StorageError(ChatAgentError):
    """持久化层错误。"""
