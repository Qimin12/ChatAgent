from dataclasses import dataclass
from typing import Any, Literal, Protocol, Sequence

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    """模型请求执行的一次工具调用。"""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Message:
    """内部统一的消息格式。assistant 可携带 tool_calls，tool 用 tool_call_id 对应调用。"""

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class FinalAnswer:
    """模型动作之一：最终答复。"""

    text: str


@dataclass(frozen=True)
class ToolCallBatch:
    """模型动作之一：一批工具调用。同一模型响应里的多个调用合计算一轮。"""

    calls: tuple[ToolCall, ...]


ModelAction = FinalAnswer | ToolCallBatch


class ModelClient(Protocol):
    """模型适配层唯一需要实现的接口。真假模型都实现它。"""

    def complete(
            self,
            messages: Sequence[Message],
            tools: Sequence[dict[str, Any]],
    ) -> ModelAction:
        ...