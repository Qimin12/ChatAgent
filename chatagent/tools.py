"""工具注册表：名称、描述、参数 Schema 与处理函数的唯一来源。"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Callable

from jsonschema import Draft202012Validator

TOOL_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class ToolContext:
    """Runtime 注入给工具的执行上下文。

    工具（例如 todo）需要知道当前是哪个 Session，但 Session ID 绝不来自模型参数，
    也不能被模型覆盖。
    """

    session_id: str
    run_id: str


ToolHandler = Callable[[dict[str, Any], ToolContext], Any]


@dataclass(frozen=True)
class ToolSpec:
    """一个工具的完整注册信息。

    handler 只接收已通过 JSON Schema 校验的参数，返回可 JSON 序列化的值；
    失败时抛出 ``ToolError`` 即可把安全的中文说明反馈给模型。
    ``timeout_seconds`` / ``max_output_chars`` 为 None 时使用 Settings 里的全局默认值。
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    timeout_seconds: float | None = None
    max_output_chars: int | None = None


class ToolRegistry:
    """工具定义与查找的唯一来源；Runtime 不依赖任何具体工具的名字。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not TOOL_NAME_PATTERN.match(spec.name):
            raise ValueError(
                f"工具名不合法: {spec.name!r}（需匹配 {TOOL_NAME_PATTERN.pattern}）"
            )
        if spec.name in self._tools:
            raise ValueError(f"工具重复注册: {spec.name}")
        if not isinstance(spec.parameters, dict) or spec.parameters.get("type") != "object":
            raise ValueError(f"工具 {spec.name} 的参数 Schema 顶层必须是 type=object 的 JSON Schema")
        Draft202012Validator.check_schema(spec.parameters)
        if spec.timeout_seconds is not None and spec.timeout_seconds <= 0:
            raise ValueError(f"工具 {spec.name} 的 timeout_seconds 必须 > 0")
        if spec.max_output_chars is not None and spec.max_output_chars < 80:
            raise ValueError(f"工具 {spec.name} 的 max_output_chars 必须 >= 80")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def definitions(self) -> list[dict[str, Any]]:
        """生成给模型看的工具定义：只含名称、描述、参数 Schema，不含实现代码。"""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": copy.deepcopy(spec.parameters),
            }
            for spec in self._tools.values()
        ]

    def validate_arguments(self, spec: ToolSpec, arguments: Any) -> str | None:
        """合法返回 None；不合法返回可以安全反馈给模型的错误说明。"""
        if not isinstance(arguments, dict):
            return "工具参数必须是一个 JSON 对象"

        validator = Draft202012Validator(spec.parameters)
        errors = sorted(
            validator.iter_errors(arguments),
            key=lambda error: tuple(str(part) for part in error.absolute_path),
        )
        if not errors:
            return None

        error = errors[0]
        path = ".".join(str(part) for part in error.absolute_path)
        prefix = f"参数 {path} 不合法" if path else "参数不合法"
        return f"{prefix}: {error.message}"
