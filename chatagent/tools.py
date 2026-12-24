import copy
from dataclasses import dataclass
from typing import Any, Callable

from jsonschema import Draft202012Validator


@dataclass(frozen=True)
class ToolSpec:
    """一个工具的完整注册信息。handler 只接收已校验的参数，返回可 JSON 序列化的值。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


class ToolRegistry:
    """工具定义与查找的唯一来源；Runtime 不依赖任何具体工具的名字。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"工具重复注册: {spec.name}")
        Draft202012Validator.check_schema(spec.parameters)
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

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
