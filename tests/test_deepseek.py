from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from chatagent import (
    AgentRuntime,
    FinalAnswer,
    Message,
    ModelConfigError,
    ModelFormatError,
    ModelRateLimitError,
    ModelRequestError,
    ModelServiceError,
    ModelTimeoutError,
    ToolCall,
    ToolCallBatch,
)
from chatagent.deepseek import DeepSeekModel, translate_openai_error
from support import make_registry


class FakeCompletions:
    """只实现适配层用到的那一个方法：chat.completions.create(**kwargs)。"""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def fake_client(*responses: Any) -> tuple[Any, FakeCompletions]:
    completions = FakeCompletions(list(responses))
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def response(
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    reasoning: str | None = None,
) -> Any:
    message = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=reasoning)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def api_tool_call(
    call_id: str = "call_1",
    name: str = "calculator",
    arguments: str = '{"expression": "2 + 3"}',
) -> Any:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_from_settings_configures_client_without_sdk_retries(monkeypatch, make_settings):
    captured: dict[str, Any] = {}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("chatagent.deepseek.openai.OpenAI", FakeOpenAI)
    model = DeepSeekModel.from_settings(
        make_settings(
            api_key="test-key",
            base_url="https://example.test/v1",
            model="deepseek-chat-test",
            temperature=0.2,
            max_output_tokens=256,
            model_timeout_seconds=7,
            model_max_retries=3,
        )
    )

    assert model.model == "deepseek-chat-test"
    assert model.temperature == pytest.approx(0.2)
    assert model.max_output_tokens == 256
    assert captured["api_key"] == "test-key"
    assert captured["base_url"] == "https://example.test/v1"
    assert captured["timeout"] == 7
    assert captured["max_retries"] == 0  # 关闭 SDK 重试，重试只由 Runtime 做


@pytest.mark.parametrize("api_key", ["", "   "])
def test_from_settings_requires_an_api_key(make_settings, api_key):
    with pytest.raises(ModelConfigError, match="DEEPSEEK_API_KEY"):
        DeepSeekModel.from_settings(make_settings(api_key=api_key))


def test_messages_and_tools_are_converted_to_chat_completions_format():
    client, completions = fake_client(response(content="4"))
    model = DeepSeekModel(client, model="test-model", temperature=0.1, max_output_tokens=77)
    messages = [
        Message(role="system", content="规则"),
        Message(role="user", content="算一下"),
        Message(
            role="assistant",
            tool_calls=(
                ToolCall(id="call_1", name="calculator", arguments={"expression": "2 + 2"}),
            ),
        ),
        Message(
            role="tool",
            content='{"ok": true, "result": 4}',
            tool_call_id="call_1",
            name="calculator",
        ),
        Message(role="user", content="继续"),
    ]

    action = model.complete(messages, make_registry().definitions())

    assert action == FinalAnswer("4")
    request = completions.requests[0]
    assert request["model"] == "test-model"
    assert request["temperature"] == pytest.approx(0.1)
    assert request["max_tokens"] == 77
    assert request["tool_choice"] == "auto"
    assert [item["role"] for item in request["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert request["messages"][0] == {"role": "system", "content": "规则"}
    assistant = request["messages"][2]
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert assistant["tool_calls"][0]["type"] == "function"
    assert assistant["tool_calls"][0]["function"]["name"] == "calculator"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {
        "expression": "2 + 2"
    }
    assert request["messages"][3]["tool_call_id"] == "call_1"
    assert request["messages"][3]["content"] == '{"ok": true, "result": 4}'

    tool = request["tools"][0]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "calculator"
    assert tool["function"]["parameters"]["required"] == ["expression"]
    # 模型只看到名称、描述、Schema，看不到本地处理函数
    assert set(tool["function"]) == {"name", "description", "parameters"}


def test_decision_and_reasoning_are_parsed():
    raw = SimpleNamespace(
        content="我先用计算器算一下。",
        tool_calls=[api_tool_call()],
        reasoning_content="内部推理内容",
    )
    client, _ = fake_client(SimpleNamespace(choices=[SimpleNamespace(message=raw)]))
    action = DeepSeekModel(client).complete([], make_registry().definitions())

    assert isinstance(action, ToolCallBatch)
    assert action.decision == "我先用计算器算一下。"
    assert action.reasoning == "内部推理内容"
    assert action.calls[0].name == "calculator"

    client2, _ = fake_client(response(content="答案是 5", reasoning="最终推理"))
    final = DeepSeekModel(client2).complete([Message(role="user", content="算")], [])
    assert final == FinalAnswer("答案是 5", reasoning="最终推理")


def test_reasoning_content_is_passed_back_within_a_run():
    client, completions = fake_client(response(content="继续"))
    messages = [
        Message(
            role="assistant",
            tool_calls=(ToolCall(id="c1", name="calculator", arguments={"expression": "1+1"}),),
            reasoning="上一轮推理",
        ),
        Message(role="tool", content='{"ok":true,"result":2}', tool_call_id="c1", name="calculator"),
    ]
    DeepSeekModel(client).complete(messages, make_registry().definitions())
    assistant = completions.requests[0]["messages"][0]
    assert assistant["reasoning_content"] == "上一轮推理"


def test_tool_call_response_is_converted_to_a_batch():
    client, _ = fake_client(response(tool_calls=[api_tool_call()]))
    model = DeepSeekModel(client)

    action = model.complete([Message(role="user", content="算")], make_registry().definitions())

    assert action == ToolCallBatch(
        calls=(ToolCall(id="call_1", name="calculator", arguments={"expression": "2 + 3"}),)
    )


def test_multiple_tool_calls_in_one_response_stay_in_one_batch():
    client, _ = fake_client(
        response(
            tool_calls=[
                api_tool_call("a", arguments='{"expression": "1 + 1"}'),
                api_tool_call("b", arguments='{"expression": "2 + 2"}'),
            ]
        )
    )
    action = DeepSeekModel(client).complete([], make_registry().definitions())

    assert isinstance(action, ToolCallBatch)
    assert [call.id for call in action.calls] == ["a", "b"]


def test_tools_and_tool_choice_are_omitted_when_none_are_offered():
    client, completions = fake_client(response(content="收尾"))
    model = DeepSeekModel(client)

    action = model.complete(
        [Message(role="system", content="s"), Message(role="user", content="u")], []
    )

    assert action == FinalAnswer("收尾")
    request = completions.requests[0]
    assert "tools" not in request
    assert "tool_choice" not in request


@pytest.mark.parametrize(
    "bad_response",
    [
        SimpleNamespace(),
        SimpleNamespace(choices=[]),
        response(content=None),
        response(content="   "),
    ],
)
def test_unusable_responses_raise_model_format_error(bad_response):
    client, _ = fake_client(bad_response)
    with pytest.raises(ModelFormatError):
        DeepSeekModel(client).complete([Message(role="user", content="hi")], [])


def test_malformed_tool_arguments_are_fed_back_by_runtime_not_crashing(make_settings):
    client, completions = fake_client(
        response(tool_calls=[api_tool_call(arguments="{not json")]),
        response(content="参数不合法，我换一种方式。"),
    )
    runtime = AgentRuntime(
        model=DeepSeekModel(client), registry=make_registry(), settings=make_settings()
    )

    result = runtime.run("算一下")

    assert result.termination_reason == "final_answer"
    assert len(completions.requests) == 2
    tool_message = completions.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    payload = json.loads(tool_message["content"])
    assert payload["ok"] is False
    assert "JSON 对象" in payload["error"]


# ───────────────────────────── SDK 异常翻译 ─────────────────────────────


def _http_request() -> httpx.Request:
    return httpx.Request("POST", "https://example.test/chat/completions")


def _status_error(error_class, status: int):
    request = _http_request()
    resp = httpx.Response(status, request=request, json={"error": {"message": "x"}})
    return error_class("x", response=resp, body=None)


@pytest.mark.parametrize(
    "factory, expected",
    [
        (lambda: _status_error(openai.AuthenticationError, 401), ModelConfigError),
        (lambda: _status_error(openai.PermissionDeniedError, 403), ModelConfigError),
        (lambda: _status_error(openai.RateLimitError, 429), ModelRateLimitError),
        (lambda: _status_error(openai.InternalServerError, 500), ModelServiceError),
        (lambda: _status_error(openai.BadRequestError, 400), ModelRequestError),
        (lambda: openai.APITimeoutError(request=_http_request()), ModelTimeoutError),
        (
            lambda: openai.APIConnectionError(request=_http_request()),
            ModelServiceError,
        ),
    ],
)
def test_sdk_errors_are_translated_to_domain_errors(factory, expected):
    translated = translate_openai_error(factory())
    assert type(translated) is expected
    assert "sk-" not in str(translated)


def test_complete_translates_sdk_error_from_the_client():
    auth_error = _status_error(openai.AuthenticationError, 401)
    client, _ = fake_client(auth_error)
    with pytest.raises(ModelConfigError, match="API Key"):
        DeepSeekModel(client).complete([Message(role="user", content="hi")], [])
