"""命令行交互入口：python -m chatagent

只负责接收输入、展示回复和查询命令，不承载任何 Agent 逻辑。
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .bootstrap import build_service
from .config import load_settings
from .errors import ModelConfigError, SettingsError
from .runtime import TERMINATION_LABELS
from .sessions import SessionService
from .text import preview
from .types import Message

_HELP = """\
可用命令：
  /help                查看本帮助
  /new [标题]          新建一个会话并切换过去
  /sessions            列出所有会话
  /switch <会话ID>     切换到已有会话（ID 可以只写前缀）
  /history [条数]      查看当前会话最近的历史消息（默认 20 条）
  /runs                查看当前会话最近的 Run
  /trace [RunID]       查看某次 Run 的 Trace（不填则看当前会话最近一次）
  /todos               查看当前会话的待办（会话之间互相隔离）
  其他输入              作为消息发给 Agent
  /exit 或 /quit       退出
"""


def _configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chatagent",
        description="自己实现的最小 Agent Runtime：命令行交互入口。",
    )
    parser.add_argument(
        "--env-file", default=".env", help="配置文件路径，默认是当前目录下的 .env"
    )
    parser.add_argument("--session", default="default", help="进入时使用的会话 ID")
    parser.add_argument("--trace", action="store_true", help="每次回复后打印完整 Trace")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdout()
    args = _build_parser().parse_args(argv)

    try:
        settings = load_settings(args.env_file)
    except SettingsError as exc:
        print(f"配置错误：{exc}")
        return 1

    try:
        service = build_service(settings)
    except ModelConfigError as exc:
        print(f"模型配置错误：{exc}")
        print("请复制 .env.example 为 .env，并填写 DEEPSEEK_API_KEY 等配置后重试。")
        return 1

    try:
        return _run_chat(service, args)
    finally:
        service.close()


def _run_chat(service: SessionService, args: argparse.Namespace) -> int:
    session_id = args.session
    service.ensure_session(session_id, title="默认会话" if session_id == "default" else None)

    print(
        f"ChatAgent 已启动（模型: {service.settings.model}，会话: {session_id}）。"
        "输入 /help 查看命令。"
    )
    while True:
        try:
            line = input(f"[{session_id}] 你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not line:
            continue
        if line.startswith("/"):
            new_session, should_exit = _handle_command(line, service, session_id)
            if should_exit:
                return 0
            if new_session is not None:
                session_id = new_session
            continue

        try:
            result = service.send_message(session_id, line)
        except ValueError as exc:
            print(f"输入无效：{exc}")
            continue
        except Exception as exc:  # 例如数据库临时不可用：不退出交互，让用户知道原因
            print(f"处理失败：{type(exc).__name__}: {exc}")
            continue
        print()
        print(result.answer)
        label = TERMINATION_LABELS.get(result.termination_reason, result.termination_reason)
        print(f"\n（终止原因：{result.termination_reason} · {label}）")
        if args.trace:
            print(result.trace.to_json())


def _handle_command(
    text: str, service: SessionService, current_session: str
) -> tuple[str | None, bool]:
    """处理 / 命令。返回 (要切换到的新会话 ID 或 None, 是否退出)。"""
    parts = text.split(maxsplit=1)
    command = parts[0].lower()
    argument = parts[1].strip() if len(parts) > 1 else ""

    if command in ("/exit", "/quit"):
        print("再见。")
        return None, True

    if command == "/help":
        print(_HELP)
        return None, False

    if command == "/new":
        title = argument or "新会话"
        new_id = service.ensure_session(None, title=title)
        print(f"已创建并切换到会话 {new_id}（{title}）。")
        return new_id, False

    if command == "/sessions":
        sessions = service.list_sessions()
        if not sessions:
            print("（还没有会话）")
            return None, False
        for session in sessions:
            marker = "*" if session.id == current_session else " "
            print(
                f"{marker} {session.id} | {session.title} | runs={session.run_count} | "
                f"updated={session.updated_at}"
            )
        return None, False

    if command == "/switch":
        if not argument:
            print("用法：/switch <会话ID>（ID 可以只写前缀）")
            return None, False
        target = _resolve_session(service, argument)
        if target is None:
            print(f"找不到会话：{argument}（用 /sessions 查看已有会话）")
            return None, False
        print(f"已切换到会话 {target.id}（{target.title}）。")
        return target.id, False

    if command == "/history":
        try:
            limit = int(argument) if argument else 20
        except ValueError:
            print("用法：/history [条数]，条数必须是整数")
            return None, False
        messages = service.history(current_session, limit=max(1, limit))
        if not messages:
            print("（当前会话还没有历史消息）")
            return None, False
        for message in messages:
            print(_format_message(message))
        return None, False

    if command == "/runs":
        runs = service.runs(current_session, limit=10)
        if not runs:
            print("（当前会话还没有 Run）")
            return None, False
        for run in runs:
            print(
                f"{run.id} | {run.created_at} | {run.termination_reason} | "
                f"输入: {preview(run.user_input, 40)} | 答复: {preview(run.answer, 40)}"
            )
        return None, False

    if command == "/trace":
        run = service.get_run(argument) if argument else None
        if run is None and not argument:
            recent = service.runs(current_session, limit=1)
            run = recent[0] if recent else None
        if run is None:
            print("找不到对应的 Run。可先用 /runs 查看当前会话的 Run ID。")
            return None, False
        trace = json.loads(run.trace_json)
        print(json.dumps(trace, ensure_ascii=False, indent=2))
        return None, False

    if command == "/todos":
        todos = service.todos(current_session)
        if not todos:
            print("（当前会话还没有待办）")
            return None, False
        for todo in todos:
            mark = "x" if todo.done else " "
            due = f" · 截止: {todo.due}" if todo.due else ""
            print(f"[{mark}] #{todo.id} {todo.title}{due}")
        return None, False

    print(f"未知命令：{command}。输入 /help 查看可用命令。")
    return None, False


def _resolve_session(service: SessionService, text: str):
    exact = service.get_session(text)
    if exact is not None:
        return exact
    matches = [session for session in service.list_sessions() if session.id.startswith(text)]
    return matches[0] if len(matches) == 1 else None


def _format_message(message: Message) -> str:
    if message.role == "user":
        return f"用户：{message.content}"
    if message.role == "assistant" and message.tool_calls:
        calls = "; ".join(
            f"{call.name}({preview(json.dumps(call.arguments, ensure_ascii=False), 120)})"
            for call in message.tool_calls
        )
        return f"助手调用工具：{calls}"
    if message.role == "assistant":
        return f"助手：{message.content}"
    if message.role == "tool":
        return f"工具结果（{message.name or 'tool'}）：{preview(message.content, 300)}"
    return f"系统反馈：{preview(message.content, 300)}"
