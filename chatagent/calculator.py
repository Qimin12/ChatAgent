import ast
import operator

from .tools import ToolSpec

_MAX_EXPRESSION_LENGTH = 200

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class CalculatorError(ValueError):
    """可预期的表达式错误，可以安全地把说明反馈给模型。"""


def _eval(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval(node.left)
        right = _eval(node.right)
        try:
            return _BINARY_OPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise CalculatorError("除数不能为 0") from exc
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    raise CalculatorError("只支持数字、括号和 + - * / // % 运算")


def calculate(expression: str) -> int | float:
    """安全计算算术表达式：用 ast 解析，绝不使用 eval。"""
    text = expression.strip()
    if not text:
        raise CalculatorError("表达式不能为空")
    if len(text) > _MAX_EXPRESSION_LENGTH:
        raise CalculatorError(f"表达式过长（最多 {_MAX_EXPRESSION_LENGTH} 个字符）")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError("表达式语法错误") from exc
    return _eval(tree)


def calculator_tool() -> ToolSpec:
    return ToolSpec(
        name="calculator",
        description="计算一个算术表达式。支持数字、括号和 + - * / // %。",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "要计算的算术表达式，例如 (2 + 3) * 4",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        handler=lambda arguments: calculate(arguments["expression"]),
    )