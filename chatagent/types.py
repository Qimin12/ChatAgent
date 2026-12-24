"""内部统一的数据类型。真假模型、Runtime 都只使用这里的结构。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, Sequence

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    """模型请求执行的一次工具调用。"""

    id: str
    name: str
    # 通常是 dict；适配层对非法 JSON 可能原样放入字符串，由 Runtime 参数校验反馈给模型。
    arguments: Any


@dataclass(frozen=True)
class Message:
    """内部统一的消息格式。

    - ``assistant`` 可携带 ``tool_calls``，此时 ``content`` 通常为空；
    - ``tool`` 用 ``tool_call_id`` 对应调用，``name`` 是工具名；
    - ``reasoning`` 只在「单次 Run 正在调用模型」时用于回传给支持推理模型的接口，
      不会被持久化，也不会作为长期记忆进入后续 Run 的上下文。
    """

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    reasoning: str | None = None


@dataclass(frozen=True)
class FinalAnswer:
    """模型动作之一：最终答复。"""

    text: str
    reasoning: str | None = None


@dataclass(frozen=True)
class ToolCallBatch:
    """模型动作之一：一批工具调用。同一模型响应里的多个调用合计算一轮。"""

    calls: tuple[ToolCall, ...]
    # 模型在发起工具调用时附带的一句简短说明，只进 Trace，不进入长期上下文。
    decision: str | None = None
    reasoning: str | None = None


ModelAction = FinalAnswer | ToolCallBatch


class ModelClient(Protocol):
    """模型适配层唯一需要实现的接口。真假模型都实现它。"""

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> ModelAction:
        ...
