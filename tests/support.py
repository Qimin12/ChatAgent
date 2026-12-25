"""测试用的小工具：可注入函数的假模型、Settings 与服务构造辅助。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Sequence

from chatagent import (
    AgentRuntime,
    FinalAnswer,
    Settings,
    ToolCallBatch,
    ToolRegistry,
    build_service,
    calculator_tool,
)
from chatagent.types import Message, ModelAction


class LambdaModel:
    """每次 ``complete`` 都调用 ``handler(messages, tools, request_index)`` 的假模型。"""

    def __init__(self, handler: Callable[[Sequence[Message], Sequence[dict[str, Any]], int], ModelAction]):
        self.handler = handler
        self.requests: list[dict[str, Any]] = []

    def complete(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> ModelAction:
        index = len(self.requests)
        self.requests.append({"messages": list(messages), "tools": list(tools)})
        return self.handler(messages, tools, index)


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(calculator_tool())
    return registry


def make_calculator_runtime(model: Any, settings: Settings) -> AgentRuntime:
    return AgentRuntime(model=model, registry=make_registry(), settings=settings)


def calc_batch(call_id: str = "call_1", expression: str = "2 + 3 * 4") -> ToolCallBatch:
    from chatagent import ToolCall

    return ToolCallBatch(
        calls=(ToolCall(id=call_id, name="calculator", arguments={"expression": expression}),)
    )


def final(text: str = "完成") -> FinalAnswer:
    return FinalAnswer(text)


def service_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "api_key": "test-key",
        "database_path": str(tmp_path / "agent.db"),
        "model_retry_backoff_seconds": 0.0,
    }
    values.update(overrides)
    return Settings(**values)


def build_test_service(tmp_path: Path, model: Any, **overrides):
    return build_service(service_settings(tmp_path, **overrides), model=model)
