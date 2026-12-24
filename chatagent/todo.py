"""todo 工具：待办增、查、改、完成状态，真正持久化到 SQLite。

待办按 Session 隔离：Session ID 由 Runtime 通过 ToolContext 注入，模型参数 Schema 里
没有 session_id，也无法覆盖它。窗口 1 的待办不会出现在窗口 2。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .errors import ToolError
from .tools import ToolContext, ToolSpec

if TYPE_CHECKING:  # 仅类型检查，避免 storage 与工具模块循环导入
    from .storage import Storage


class TodoError(ToolError):
    """待办操作失败，消息可以安全反馈给模型。"""


_ACTIONS = ["add", "list", "update", "complete", "reopen", "delete"]


def _clean_title(value: Any, action: str) -> str:
    text = (value or "").strip() if isinstance(value, str) else ""
    if not text:
        raise TodoError(f"action={action} 需要非空的 title")
    if len(text) > 500:
        raise TodoError("title 过长（最多 500 个字符）")
    return text


def _clean_due(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) > 100:
        raise TodoError("due 过长（最多 100 个字符）")
    return text


def _not_found(todo_id: int) -> str:
    # 不区分「不存在」与「属于其他会话」，避免泄露出别的窗口有没有这条待办。
    return f"当前会话中不存在 ID 为 {todo_id} 的待办"


def _handle_todo(storage: "Storage", arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    session_id = context.session_id
    action = arguments["action"]

    if action == "add":
        title = _clean_title(arguments.get("title"), action)
        due = _clean_due(arguments.get("due")) if "due" in arguments else None
        todo = storage.add_todo(session_id, title, due)
        return {"todo": todo.to_dict()}

    if action == "list":
        include_completed = bool(arguments.get("include_completed", True))
        todos = storage.list_todos(session_id, include_completed=include_completed)
        return {"todos": [todo.to_dict() for todo in todos], "count": len(todos)}

    todo_id = arguments.get("todo_id")
    if todo_id is None:
        raise TodoError(f"action={action} 需要 todo_id")

    if action == "update":
        changes: dict[str, Any] = {}
        if "title" in arguments:
            changes["title"] = _clean_title(arguments.get("title"), action)
        if "due" in arguments:
            changes["due"] = _clean_due(arguments.get("due"))
        if not changes:
            raise TodoError("action=update 至少需要 title 或 due 之一")
        todo = storage.update_todo(session_id, todo_id, **changes)
        if todo is None:
            raise TodoError(_not_found(todo_id))
        return {"todo": todo.to_dict()}

    if action in ("complete", "reopen"):
        todo = storage.set_todo_done(session_id, todo_id, done=(action == "complete"))
        if todo is None:
            raise TodoError(_not_found(todo_id))
        return {"todo": todo.to_dict()}

    if action == "delete":
        if not storage.delete_todo(session_id, todo_id):
            raise TodoError(_not_found(todo_id))
        return {"deleted": todo_id}

    raise TodoError(f"不支持的 action: {action}")


def todo_tool(storage: "Storage") -> ToolSpec:
    """创建绑定到 storage 的 todo 工具。"""
    return ToolSpec(
        name="todo",
        description=(
            "管理当前会话的待办（按会话隔离；session_id 由系统自动绑定，不要也不能传入）。"
            "action=add 新增待办（需要 title，可选 due）；list 查看全部待办（可传 include_completed=false 只看未完成）；"
            "update 修改标题或截止时间（需要 todo_id，以及 title 和/或 due）；"
            "complete 标记完成；reopen 恢复未完成；delete 删除。"
            "除 add 外都需要 todo_id（整数）。待办的真实状态以本工具返回为准。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": _ACTIONS,
                    "description": "要执行的操作",
                },
                "todo_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "待办 ID；update/complete/reopen/delete 必填",
                },
                "title": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 500,
                    "description": "待办标题；add 必填，update 时为新标题",
                },
                "due": {
                    "type": "string",
                    "maxLength": 100,
                    "description": "可选截止时间，原样保存，例如 2026-12-25 或 周五",
                },
                "include_completed": {
                    "type": "boolean",
                    "description": "仅 list 使用：是否包含已完成待办，默认 true",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        handler=lambda arguments, context: _handle_todo(storage, arguments, context),
    )
