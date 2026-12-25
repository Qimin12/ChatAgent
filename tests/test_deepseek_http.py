"""走真实 openai SDK 的离线集成测试：本地假服务器扮演 DeepSeek。

验证的链路：Settings → DeepSeekModel.from_settings() → openai.OpenAI → HTTP 请求 →
响应对象 → ToolCallBatch → Runtime 执行 calculator → 第二次请求 → 最终答复。
不需要网络，也不需要真实 API Key（用的是本机回环地址和测试用假 Key）。
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from chatagent import AgentRuntime, Settings, ToolRegistry, calculator_tool
from chatagent.deepseek import DeepSeekModel


def _completion(model: str, message: dict[str, Any], finish_reason: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }


def test_full_tool_round_trip_through_the_real_openai_sdk():
    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - http.server 的命名约定
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            requests.append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "body": body,
                }
            )
            has_tool_result = any(msg.get("role") == "tool" for msg in body["messages"])
            if has_tool_result:
                payload = _completion(
                    body["model"],
                    {"role": "assistant", "content": "结果是 5。"},
                    "stop",
                )
            else:
                payload = _completion(
                    body["model"],
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "calculator",
                                    "arguments": '{"expression": "2 + 3"}',
                                },
                            }
                        ],
                    },
                    "tool_calls",
                )
            data = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        settings = Settings(
            api_key="test-key",
            base_url=f"http://127.0.0.1:{server.server_port}",
            model="test-model",
            temperature=0.0,
            max_output_tokens=128,
        )
        registry = ToolRegistry()
        registry.register(calculator_tool())
        model = DeepSeekModel.from_settings(settings)
        result = AgentRuntime(model=model, registry=registry, settings=settings).run(
            "2 + 3 等于多少？"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result.termination_reason == "final_answer"
    assert result.answer == "结果是 5。"
    assert len(requests) == 2
    assert requests[0]["path"] == "/chat/completions"
    assert requests[0]["authorization"] == "Bearer test-key"
    first_body = requests[0]["body"]
    assert first_body["model"] == "test-model"
    assert first_body["temperature"] == 0.0
    assert first_body["max_tokens"] == 128
    assert first_body["tools"][0]["type"] == "function"
    assert first_body["tools"][0]["function"]["name"] == "calculator"
    assert first_body["tool_choice"] == "auto"

    second_messages = requests[1]["body"]["messages"]
    assert [msg["role"] for msg in second_messages] == ["system", "user", "assistant", "tool"]
    assert second_messages[2]["tool_calls"][0]["id"] == "call_1"
    assert json.loads(second_messages[3]["content"]) == {"ok": True, "result": 5}
    assert "Authorization" not in json.dumps(result.trace.events)
    assert "test-key" not in result.trace.to_json()
