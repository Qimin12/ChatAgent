import json
from typing import Any


class Trace:
    """一次 Run 的结构化执行日志。只用于排查问题，永远不进入模型上下文。"""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def record(self, event: str, **fields: Any) -> None:
        self.events.append({"seq": len(self.events) + 1, "event": event, **fields})

    def to_json(self) -> str:
        return json.dumps(self.events, ensure_ascii=False, indent=2)