"""最薄的网页聊天界面：Python 标准库 http.server + 原生 JS，不额外引入依赖。

运行：python -m chatagent.web [--host 127.0.0.1] [--port 8000] [--env-file .env]

界面只做三件事：新建/切换会话、发消息看回复、查看待办/Trace。所有 Agent 逻辑仍在
SessionService / Runtime 里；两个浏览器窗口选不同会话，就是题目要求的“两个窗口”。
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote, urlparse

from .bootstrap import build_service
from .config import load_settings
from .errors import ModelConfigError, SettingsError
from .sessions import SessionService
from .storage import RunRecord, Session, Todo
from .types import Message, ToolCall

_STATIC_DIR = Path(__file__).with_name("web")
_STATIC_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}
_MAX_BODY_BYTES = 1_000_000


def _session_json(session: Session) -> dict[str, Any]:
    return {
        "id": session.id,
        "title": session.title,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "run_count": session.run_count,
    }


def _run_json(run: RunRecord) -> dict[str, Any]:
    return {
        "id": run.id,
        "session_id": run.session_id,
        "user_input": run.user_input,
        "answer": run.answer,
        "termination_reason": run.termination_reason,
        "status": run.status,
        "created_at": run.created_at,
        "finished_at": run.finished_at,
    }


def _todo_json(todo: Todo) -> dict[str, Any]:
    return todo.to_dict()


def _tool_call_json(call: ToolCall) -> dict[str, Any]:
    return {"id": call.id, "name": call.name, "arguments": call.arguments}


def _message_json(message: Message) -> dict[str, Any]:
    return {
        "role": message.role,
        "content": message.content,
        "name": message.name,
        "tool_calls": [_tool_call_json(call) for call in message.tool_calls],
    }


class AgentHTTPHandler(BaseHTTPRequestHandler):
    """只处理少量 JSON API 与三个静态文件。"""

    server_version = "ChatAgent-Web/1.0"

    @property
    def service(self) -> SessionService:
        return self.server.service  # type: ignore[attr-defined]

    # ───────────────────────────── GET ─────────────────────────────

    def do_GET(self) -> None:  # noqa: N802 (http.server naming convention)
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            self._send_static("index.html")
            return
        if path in ("/app.js", "/style.css"):
            self._send_static(path.lstrip("/"))
            return

        if path == "/api/sessions":
            sessions = [
                _session_json(session) for session in self.service.list_sessions()
            ]
            self._send_json({"sessions": sessions})
            return

        parts = _split_path(path)
        if len(parts) == 3 and parts[:2] == ["api", "sessions"]:
            session_id = parts[2]
            state = self._session_state(session_id)
            if state is None:
                self._send_error(404, "找不到会话")
                return
            self._send_json(state)
            return

        if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "trace":
            run = self.service.get_run(parts[2])
            if run is None:
                self._send_error(404, "找不到 Run")
                return
            self._send_json({"run_id": run.id, "trace": json.loads(run.trace_json)})
            return

        self._send_error(404, "未找到")

    # ───────────────────────────── POST ─────────────────────────────

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        payload = self._read_json_body()
        if payload is None:
            return  # _read_json_body 已经发送了错误响应

        if path == "/api/sessions":
            title = str(payload.get("title") or "").strip() or "新会话"
            session_id = self.service.ensure_session(None, title=title)
            session = self.service.get_session(session_id)
            assert session is not None
            self._send_json({"session": _session_json(session)}, status=201)
            return

        parts = _split_path(path)
        if len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] == "messages":
            session_id = parts[2]
            if self.service.get_session(session_id) is None:
                self._send_error(404, "找不到会话")
                return
            content = payload.get("content")
            if not isinstance(content, str) or not content.strip():
                self._send_error(400, "消息不能为空")
                return
            try:
                result = self.service.send_message(session_id, content)
            except ValueError as exc:
                self._send_error(400, str(exc))
                return
            self._send_json(
                {
                    "run_id": result.run_id,
                    "answer": result.answer,
                    "termination_reason": result.termination_reason,
                }
            )
            return

        self._send_error(404, "未找到")

    # ───────────────────────────── 业务辅助 ─────────────────────────────

    def _session_state(self, session_id: str) -> dict[str, Any] | None:
        session = self.service.get_session(session_id)
        if session is None:
            return None
        return {
            "session": _session_json(session),
            "messages": [_message_json(m) for m in self.service.history(session_id)],
            "runs": [_run_json(r) for r in self.service.runs(session_id, limit=20)],
            "todos": [_todo_json(t) for t in self.service.todos(session_id)],
        }

    def _read_json_body(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send_error(400, "Content-Length 不合法")
            return None
        if length < 0 or length > _MAX_BODY_BYTES:
            self._send_error(413, "请求体过大")
            return None
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error(400, "请求体必须是 JSON")
            return None
        if not isinstance(payload, dict):
            self._send_error(400, "请求体必须是 JSON 对象")
            return None
        return payload

    # ───────────────────────────── 响应辅助 ─────────────────────────────

    def _send_json(self, payload: Any, *, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, status: int, message: str) -> None:
        self._send_json({"error": message}, status=status)

    def _send_static(self, name: str) -> None:
        content_type = _STATIC_TYPES.get(name)
        if content_type is None:
            self._send_error(404, "未找到")
            return
        path = _STATIC_DIR / name
        if not path.is_file():
            self._send_error(404, "缺少静态文件")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        # 默认访问日志会打印每条请求；演示界面保持终端安静，错误由 _send_error 呈现。
        pass


def _split_path(path: str) -> list[str]:
    return [unquote(part) for part in path.strip("/").split("/") if part]


def create_server(service: SessionService, host: str = "127.0.0.1", port: int = 8000):
    """创建可测试的 HTTP 服务；调用方负责 serve_forever / server_close。"""
    server = ThreadingHTTPServer((host, port), AgentHTTPHandler)
    server.daemon_threads = True
    server.service = service  # type: ignore[attr-defined]
    return server


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        prog="python -m chatagent.web", description="ChatAgent 的最薄网页聊天界面"
    )
    parser.add_argument("--env-file", default=".env", help="配置文件路径，默认 .env")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.env_file)
    except SettingsError as exc:
        print(f"配置错误：{exc}")
        return 1

    try:
        service = build_service(settings)
    except ModelConfigError as exc:
        print(f"模型配置错误：{exc}")
        return 1

    server = create_server(service, args.host, args.port)
    print(f"ChatAgent 网页界面：http://{args.host}:{args.port}  （Ctrl+C 退出）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
