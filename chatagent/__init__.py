"""ChatAgent 核心包：Runtime、工具注册表、假模型与内部消息类型。"""

from .calculator import calculator_tool
from .fake_model import ScriptedModel
from .runtime import STEP_EXHAUSTED_MESSAGE, AgentRuntime, RunResult
from .tools import ToolRegistry, ToolSpec
from .trace import Trace
from .types import (
    FinalAnswer,
    Message,
    ModelAction,
    ModelClient,
    ToolCall,
    ToolCallBatch,
)

__all__ = [
    "STEP_EXHAUSTED_MESSAGE",
    "AgentRuntime",
    "FinalAnswer",
    "Message",
    "ModelAction",
    "ModelClient",
    "RunResult",
    "ScriptedModel",
    "ToolCall",
    "ToolCallBatch",
    "ToolRegistry",
    "ToolSpec",
    "Trace",
    "calculator_tool",
]
