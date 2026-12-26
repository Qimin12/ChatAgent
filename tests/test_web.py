from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from chatagent import FinalAnswer, ScriptedModel
from chatagent.web import create_server
from support import build_test_service


def _request(port: int, method: str, path: str, payload: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.headers.get("Content-Type"), response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type"), exc.read().decode("utf-8")


def _start(service):
    server = create_server(service, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_web_api_lifecycle(project_tmp_path):
    service = build_test_service(
        project_tmp_path, ScriptedModel([FinalAnswer("你好，我是网页版。")])
    )
    server, thread = _start(service)
    try:
        port = server.server_port

        status, content_type, body = _request(port, "GET", "/")
        assert status == 200
        assert content_type.startswith("text/html")
        assert "ChatAgent" in body

        status, content_type, body = _request(port, "GET", "/app.js")
        assert status == 200 and content_type.startswith("text/javascript")
        assert "sendMessage" in body

        status, _, body = _request(port, "GET", "/api/sessions")
        assert status == 200 and json.loads(body)["sessions"] == []

        status, _, body = _request(port, "POST", "/api/sessions", {"title": "网页窗口"})
        assert status == 201
        session = json.loads(body)["session"]
        session_id = session["id"]
        assert session["title"] == "网页窗口"

        status, _, body = _request(
            port, "POST", f"/api/sessions/{session_id}/messages", {"content": "你好"}
        )
        assert status == 200
        result = json.loads(body)
        assert result["answer"] == "你好，我是网页版。"
        assert result["termination_reason"] == "final_answer"
        assert result["run_id"]

        status, _, body = _request(port, "GET", f"/api/sessions/{session_id}")
        state = json.loads(body)
        assert state["session"]["title"] == "网页窗口"
        assert [m["role"] for m in state["messages"]] == ["user", "assistant"]
        assert state["messages"][1]["content"] == "你好，我是网页版。"
        assert len(state["runs"]) == 1
        assert state["todos"] == []

        status, _, body = _request(port, "GET", f"/api/runs/{result['run_id']}/trace")
        trace_payload = json.loads(body)
        assert trace_payload["run_id"] == result["run_id"]
        events = [event["event"] for event in trace_payload["trace"]]
        assert events[0] == "run_started" and events[-1] == "run_finished"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        service.close()


def test_web_rejects_bad_requests_and_hides_other_sessions(project_tmp_path):
    service = build_test_service(
        project_tmp_path, ScriptedModel([FinalAnswer("第一个会话的回复")])
    )
    server, thread = _start(service)
    try:
        port = server.server_port

        # 空消息 → 400
        _, _, body = _request(port, "POST", "/api/sessions", {"title": "A"})
        session_id = json.loads(body)["session"]["id"]
        status, _, body = _request(
            port, "POST", f"/api/sessions/{session_id}/messages", {"content": "   "}
        )
        assert status == 400 and "不能为空" in json.loads(body)["error"]

        # 不存在的会话 / Run → 404
        status, _, body = _request(port, "GET", "/api/sessions/no-such-session")
        assert status == 404
        status, _, body = _request(port, "GET", "/api/runs/no-such-run/trace")
        assert status == 404

        # 不存在的路径 → 404
        status, _, _ = _request(port, "GET", "/api/unknown")
        assert status == 404

        # 新会话拥有独立历史
        _, _, body = _request(port, "POST", "/api/sessions", {"title": "B"})
        other_id = json.loads(body)["session"]["id"]
        _, _, body = _request(port, "GET", "/api/sessions")
        assert len(json.loads(body)["sessions"]) == 2
        _, _, body = _request(port, "GET", f"/api/sessions/{other_id}")
        assert json.loads(body)["messages"] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        service.close()
