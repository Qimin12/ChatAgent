"""字符串小工具：Trace / 摘要里只放预览，避免把大段文本原样塞进日志。"""

from __future__ import annotations


def preview(text: str | None, limit: int = 200) -> str:
    """最多返回 limit 个字符的预览，超长时以省略号结尾。"""
    if not text:
        return ""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[: max(0, limit)]
    return text[: limit - 1] + "…"


def elide_middle(text: str, limit: int) -> str:
    """把超长文本从中间省略，保留开头和结尾，结果不超过 limit 个字符。"""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker = "\n…（中间内容过长，已省略）…\n"
    if len(marker) >= limit:
        return text[:limit]
    remaining = limit - len(marker)
    head = (remaining + 1) // 2
    tail = remaining - head
    return text[:head] + marker + (text[-tail:] if tail > 0 else "")
