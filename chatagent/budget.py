"""上下文预算的字符估算与兜底裁剪。

为什么用字符数：不同模型的分词器不同，本项目不引入额外依赖做精确 token 计数。
中文约 1 字符 ≈ 1 token、英文更省，所以「字符上限」是简单且偏保守的预算。

这里只做两件事：
- ``message_chars`` / ``messages_chars``：估算一条消息、一组消息占用的预算；
- ``fit_messages_to_budget``：预算仍不够时逐级降级（缩短旧工具结果 → 缩短普通文本 → 最后才动 system）。

正常路径下，历史压缩（context.py）先把上下文压进「提示词预算」；本模块是硬上限前的最后保险。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Sequence

from .types import Message, ToolCall

# 最小消息开销：role、分隔符、字段名等结构成本。
MESSAGE_OVERHEAD = 16
TRUNCATION_MARK = "…[已按上下文预算截断]"
MIN_TOOL_CONTENT_CHARS = 80
_MIN_TEXT_CHARS = 20


def _arguments_text(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return repr(arguments)


def tool_call_chars(call: ToolCall) -> int:
    return MESSAGE_OVERHEAD + len(call.id) + len(call.name) + len(_arguments_text(call.arguments))


def message_chars(message: Message) -> int:
    """估算一条内部 Message 在请求中占用的字符数（内容 + 结构 + 工具调用参数）。"""
    size = MESSAGE_OVERHEAD + len(message.content)
    if message.tool_call_id:
        size += len(message.tool_call_id)
    if message.name:
        size += len(message.name)
    for call in message.tool_calls:
        size += tool_call_chars(call)
    return size


def messages_chars(messages: Sequence[Message]) -> int:
    return sum(message_chars(message) for message in messages)


@dataclass(frozen=True)
class FitResult:
    """裁剪结果。若 chars_after 仍大于预算，说明连最小结构都放不下（正常配置不会发生）。"""

    messages: list[Message]
    chars_before: int
    chars_after: int
    trimmed_tool_messages: int = 0
    trimmed_text_messages: int = 0


def shrink_tool_content(content: str, target_chars: int) -> str | None:
    """把一条工具结果的 JSON 文本压缩到不超过 target_chars，仍然保持合法 JSON。

    保留 ``ok``（如果原来是布尔值），加上 ``truncated`` 和 ``preview`` 字段。
    无法压缩到目标长度时返回 None。
    """
    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        payload = None

    ok_value: bool | None = None
    if isinstance(payload, dict) and isinstance(payload.get("ok"), bool):
        ok_value = payload["ok"]

    base: dict[str, Any] = {"ok": ok_value, "truncated": True, "preview": ""}
    if ok_value is None:
        base.pop("ok")

    def dump(preview: str) -> str:
        return json.dumps({**base, "preview": preview}, ensure_ascii=False, separators=(",", ":"))

    if len(dump("")) > target_chars:
        return None

    preview_length = max(0, target_chars - len(dump("")))
    preview = content[:preview_length]
    while True:
        candidate = dump(preview)
        if len(candidate) <= target_chars:
            return candidate
        if not preview:
            return None
        # JSON 转义会让预览变长；按超出量继续收缩。
        preview = preview[: max(0, len(preview) - (len(candidate) - target_chars) - 1)]


def fit_messages_to_budget(messages: Sequence[Message], max_chars: int) -> FitResult:
    """在不超过 max_chars 的前提下尽量保留信息。

    降级顺序（越靠前越先牺牲）：
    1. 从最旧的工具结果开始，缩短内容；
    2. 从最旧的普通文本开始，缩短内容（保留至少 _MIN_TEXT_CHARS 个字符）；
    3. 最后才缩短 system 文本。

    不删除、不重排任何消息，因此 assistant 工具调用与对应结果始终成对出现。
    """
    items = list(messages)
    before = messages_chars(items)
    if before <= max_chars:
        return FitResult(messages=items, chars_before=before, chars_after=before)

    trimmed_tool = 0
    trimmed_text = 0

    # 1) 工具结果：保留合法 JSON 与 ok 标记，只替换为截断预览。
    for index, message in enumerate(items):
        total = messages_chars(items)
        if total <= max_chars:
            break
        if message.role != "tool" or len(message.content) <= MIN_TOOL_CONTENT_CHARS:
            continue
        deficit = total - max_chars
        target = max(MIN_TOOL_CONTENT_CHARS, len(message.content) - deficit - 8)
        if target >= len(message.content):
            continue
        shrunk = shrink_tool_content(message.content, target)
        if shrunk is None or len(shrunk) >= len(message.content):
            continue
        items[index] = replace(message, content=shrunk)
        trimmed_tool += 1

    # 2) 普通文本（用户 / 助手 / 系统反馈）。
    for index, message in enumerate(items):
        total = messages_chars(items)
        if total <= max_chars:
            break
        if message.role == "system" or not message.content:
            continue
        deficit = total - max_chars
        target = len(message.content) - deficit - len(TRUNCATION_MARK)
        if target < _MIN_TEXT_CHARS:
            target = _MIN_TEXT_CHARS
        if target >= len(message.content):
            continue
        items[index] = replace(message, content=message.content[:target] + TRUNCATION_MARK)
        trimmed_text += 1

    # 3) 最后才动 system 提示词。
    for index, message in enumerate(items):
        total = messages_chars(items)
        if total <= max_chars:
            break
        if message.role != "system" or not message.content:
            continue
        deficit = total - max_chars
        target = len(message.content) - deficit - len(TRUNCATION_MARK)
        if target < 0:
            target = 0
        if target >= len(message.content):
            continue
        items[index] = replace(message, content=message.content[:target] + TRUNCATION_MARK)
        trimmed_text += 1

    after = messages_chars(items)
    return FitResult(
        messages=items,
        chars_before=before,
        chars_after=after,
        trimmed_tool_messages=trimmed_tool,
        trimmed_text_messages=trimmed_text,
    )
