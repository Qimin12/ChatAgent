"""结构化 Trace：只用于排查问题，永远不进入模型上下文。"""

from __future__ import annotations

import json
from typing import Any


class Trace:
    """一次 Run 的事件序列。事件名与字段见 README 的「Trace」一节。"""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def record(self, event: str, **fields: Any) -> None:
        self.events.append({"seq": len(self.events) + 1, "event": event, **fields})

    def to_json(self) -> str:
        return json.dumps(self.events, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Trace":
        trace = cls()
        trace.events = list(json.loads(text))
        return trace
