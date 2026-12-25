from __future__ import annotations

import json
import time

import pytest

from chatagent import (
    STEP_EXHAUSTED_MESSAGE,
    AgentRuntime,
    FinalAnswer,
    ModelConfigError,
    ModelFormatError,
    ModelRateLimitError,
    ModelRequestError,
    ModelServiceError,
    ModelTimeoutError,
    ScriptedModel,
    ToolCall,
    ToolCallBatch,
    ToolSpec,
)
from support import LambdaModel, calc_batch, make_registry


def event_names(result) -> list[str]:
    return [event["event"] for event in result.trace.events]


def last_tool_payload(model, request_index: int = 1) -> dict:
    message = model.requests[request_index]["messages"][-1]
    assert message.role == "tool"
    return json.loads(message.content)


def test_direct_final_answer(make_settings):
    model = ScriptedModel([FinalAnswer("你好。")])
    runtime = AgentRuntime(model, make_registry(), make_settings())

    result = runtime.run("你好")

    assert result.answer == "你好。"
    assert result.termination_reason == "final_answer"
    assert [m.role for m in model.requests[0]["messages"]] == ["system", "user"]
    assert [tool["name"] for tool in model.requests[0]["tools"]] == ["calculator"]
    assert event_names(result) == ["run_started", "model_request", "model_action", "run_finished"]
    # 本轮新产生的消息：用户输入 + 最终答复
    assert [m.role for m in result.messages] == ["user", "assistant"]
    assert result.messages[0].content == "你好"
    assert result.messages[1].content == "你好。"


def test_tool_call_then_final_answer(make_settings):
    model = ScriptedModel([calc_batch(), FinalAnswer("结果是 14。")])
    runtime = AgentRuntime(model, make_registry(), make_settings())

    result = runtime.run("2 + 3 * 4 等于多少？")

    assert result.answer == "结果是 14。"
    assert result.termination_reason == "final_answer"
    assert len(model.requests) == 2

    first_context = model.requests[0]["messages"]
    assert [message.role for message in first_context] == ["system", "user"]

    second_context = model.requests[1]["messages"]
    assert [message.role for message in second_context] == ["system", "user", "assistant", "tool"]
    assert second_context[2].tool_calls[0].name == "calculator"
    assert second_context[3].tool_call_id == "call_1"
    assert json.loads(second_context[3].content) == {"ok": True, "result": 14}

    assert event_names(result) == [
        "run_started",
        "model_request",
        "model_action",
        "tool_validation",
        "tool_result",
        "model_request",
        "model_action",
        "run_finished",
    ]
    assert result.trace.events[-1]["termination_reason"] == "final_answer"


def test_tool_definition_is_generated_from_registry(make_settings):
    model = ScriptedModel([FinalAnswer("你好。")])
    AgentRuntime(model, make_registry(), make_settings()).run("你好")

    offered = model.requests[0]["tools"]
    assert [tool["name"] for tool in offered] == ["calculator"]
    assert offered[0]["parameters"]["required"] == ["expression"]
    assert "算术表达式" in offered[0]["description"]
    # 模型只看到名称、描述、Schema，看不到处理函数
    assert set(offered[0]) == {"name", "description", "parameters"}


def test_new_tool_only_needs_registration(make_settings):
    registry = make_registry()
    registry.register(
        ToolSpec(
            name="echo",
            description="原样返回用户给的 text。",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
            handler=lambda arguments, context: {"echo": arguments["text"]},
        )
    )
    model = ScriptedModel(
        [
            ToolCallBatch(calls=(ToolCall(id="call_echo", name="echo", arguments={"text": "你好"}),)),
            FinalAnswer("已回显。"),
        ]
    )

    result = AgentRuntime(model, registry, make_settings()).run("原样返回 你好")

    assert result.answer == "已回显。"
    tool_message = model.requests[1]["messages"][-1]
    assert json.loads(tool_message.content) == {"ok": True, "result": {"echo": "你好"}}


def test_unknown_tool_is_returned_as_error_and_loop_continues(make_settings):
    batch = ToolCallBatch(calls=(ToolCall(id="call_x", name="search", arguments={"query": "hi"}),))
    model = ScriptedModel([batch, FinalAnswer("没有 search 工具，我直接回答。")])

    result = AgentRuntime(model, make_registry(), make_settings()).run("查一下")

    payload = last_tool_payload(model)
    assert payload["ok"] is False
    assert payload["error_type"] == "unknown_tool"
    assert "未知工具" in payload["error"]
    assert result.termination_reason == "final_answer"


@pytest.mark.parametrize(
    "arguments",
    [{"expression": 123}, {}, {"expression": "1 + 1", "extra": 1}],
)
def test_invalid_arguments_are_returned_as_error(make_settings, arguments):
    batch = ToolCallBatch(
        calls=(ToolCall(id="call_bad", name="calculator", arguments=arguments),)
    )
    model = ScriptedModel([batch, FinalAnswer("参数有误，我无法计算。")])

    result = AgentRuntime(model, make_registry(), make_settings()).run("算一下")

    payload = last_tool_payload(model)
    assert payload["ok"] is False
    assert payload["error_type"] == "invalid_arguments"
    assert "不合法" in payload["error"]
    assert result.termination_reason == "final_answer"


def test_malformed_json_arguments_are_returned_as_error(make_settings):
    batch = ToolCallBatch(
        calls=(ToolCall(id="call_bad", name="calculator", arguments="{not json"),)
    )
    model = ScriptedModel([batch, FinalAnswer("参数有误。")])
    AgentRuntime(model, make_registry(), make_settings()).run("算一下")
    payload = last_tool_payload(model)
    assert payload["ok"] is False
    assert "JSON 对象" in payload["error"]


def test_tool_exception_becomes_failed_result(make_settings):
    model = ScriptedModel([calc_batch(expression="1 / 0"), FinalAnswer("不能除以零。")])

    result = AgentRuntime(model, make_registry(), make_settings()).run("1 / 0")

    payload = last_tool_payload(model)
    assert payload["ok"] is False
    assert "除数不能为 0" in payload["error"]
    assert payload["error_type"] == "CalculatorError"
    tool_result = next(event for event in result.trace.events if event["event"] == "tool_result")
    assert tool_result["ok"] is False
    assert "duration_ms" in tool_result


def test_max_tool_rounds_stops_the_loop(make_settings):
    model = ScriptedModel([calc_batch(f"call_{i}") for i in range(1, 4)])
    runtime = AgentRuntime(model, make_registry(), make_settings(max_tool_rounds=2))

    result = runtime.run("一直算")

    assert result.termination_reason == "max_steps_exhausted"
    assert result.answer == STEP_EXHAUSTED_MESSAGE
    assert len(model.requests) == 3
    assert len(model.requests[0]["tools"]) == 1
    assert len(model.requests[1]["tools"]) == 1
    assert model.requests[2]["tools"] == []  # 收尾调用禁止工具
    assert event_names(result).count("tool_result") == 2
    assert event_names(result).count("closing_tool_calls_rejected") == 1
    assert result.trace.events[-1]["termination_reason"] == "max_steps_exhausted"
    assert result.trace.events[-1]["tool_rounds_used"] == 2


def test_max_tool_rounds_allows_one_closing_answer(make_settings):
    model = ScriptedModel(
        [calc_batch("call_1"), calc_batch("call_2"), FinalAnswer("两次结果都是 14。")]
    )
    runtime = AgentRuntime(model, make_registry(), make_settings(max_tool_rounds=2))

    result = runtime.run("算两次")

    assert result.answer == "两次结果都是 14。"
    assert result.termination_reason == "max_steps_final_answer"
    assert model.requests[2]["tools"] == []
    assert event_names(result).count("tool_result") == 2


def test_multiple_tool_calls_in_one_batch_count_as_one_round(make_settings):
    batch = ToolCallBatch(
        calls=(
            ToolCall(id="a", name="calculator", arguments={"expression": "1 + 1"}),
            ToolCall(id="b", name="calculator", arguments={"expression": "2 + 2"}),
        )
    )
    model = ScriptedModel([batch, FinalAnswer("两个结果是 2 和 4。")])
    runtime = AgentRuntime(model, make_registry(), make_settings(max_tool_rounds=1))

    result = runtime.run("算两个")

    assert result.termination_reason == "max_steps_final_answer"
    assert len(model.requests) == 2
    assert model.requests[1]["tools"] == []
    assert event_names(result).count("tool_result") == 2
    roles = [m.role for m in model.requests[1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool"]
    assert result.trace.events[-1]["tool_rounds_used"] == 1


def test_model_format_error_is_fed_back_and_consumes_a_round(make_settings):
    def handler(messages, tools, index):
        if index == 0:
            raise ModelFormatError("响应里既没有内容也没有工具调用")
        return FinalAnswer("好了")

    model = LambdaModel(handler)
    result = AgentRuntime(model, make_registry(), make_settings(max_tool_rounds=2)).run("你好")

    assert result.termination_reason == "final_answer"
    assert len(model.requests) == 2
    feedback = model.requests[1]["messages"][-1]
    assert feedback.role == "system"
    assert "无法使用" in feedback.content
    assert "model_output_invalid" in event_names(result)
    assert result.trace.events[-1]["tool_rounds_used"] == 1


def test_repeated_model_format_errors_end_at_max_steps(make_settings):
    def handler(messages, tools, index):
        raise ModelFormatError("格式错误")

    model = LambdaModel(handler)
    result = AgentRuntime(model, make_registry(), make_settings(max_tool_rounds=2)).run("你好")

    assert result.termination_reason == "max_steps_exhausted"
    assert result.answer == STEP_EXHAUSTED_MESSAGE
    assert len(model.requests) == 3
    assert model.requests[2]["tools"] == []


def test_empty_final_answer_is_treated_as_invalid_output(make_settings):
    actions = iter([FinalAnswer("   "), FinalAnswer("好了")])
    model = LambdaModel(lambda messages, tools, index: next(actions))
    result = AgentRuntime(model, make_registry(), make_settings()).run("你好")
    assert result.termination_reason == "final_answer"
    assert "model_output_invalid" in event_names(result)


@pytest.mark.parametrize(
    "error_type",
    [ModelTimeoutError, ModelRateLimitError, ModelServiceError],
)
def test_retryable_model_errors_are_retried_then_succeed(make_settings, error_type):
    def handler(messages, tools, index):
        if index == 0:
            raise error_type("临时错误")
        return FinalAnswer("恢复了")

    model = LambdaModel(handler)
    result = AgentRuntime(model, make_registry(), make_settings(model_max_retries=1)).run("你好")

    assert result.termination_reason == "final_answer"
    assert len(model.requests) == 2
    retries = [event for event in result.trace.events if event["event"] == "model_retry"]
    assert len(retries) == 1
    assert retries[0]["wait_seconds"] == 0  # 测试配置把退避设为 0


def test_retry_count_is_bounded_and_then_reports_model_error(make_settings):
    def handler(messages, tools, index):
        raise ModelTimeoutError("超时了")

    model = LambdaModel(handler)
    result = AgentRuntime(model, make_registry(), make_settings(model_max_retries=2)).run("你好")

    assert len(model.requests) == 3  # 首次 + 2 次重试
    assert result.termination_reason == "model_error"
    assert "模型调用失败" in result.answer
    assert len([e for e in result.trace.events if e["event"] == "model_retry"]) == 2
    assert any(e["event"] == "model_call_failed" for e in result.trace.events)


@pytest.mark.parametrize(
    "error, expected_reason, expected_text",
    [
        (ModelConfigError("API Key 无效"), "config_error", "模型配置错误"),
        (ModelRequestError("HTTP 400"), "model_error", "模型调用失败"),
    ],
)
def test_non_retryable_model_errors_are_not_retried(
    make_settings, error, expected_reason, expected_text
):
    def handler(messages, tools, index):
        raise error

    model = LambdaModel(handler)
    result = AgentRuntime(model, make_registry(), make_settings(model_max_retries=3)).run("你好")

    assert len(model.requests) == 1
    assert result.termination_reason == expected_reason
    assert expected_text in result.answer
    assert any(e["event"] == "model_call_failed" for e in result.trace.events)


def test_closing_call_failure_ends_with_steps_exhausted(make_settings):
    def handler(messages, tools, index):
        if index < 2:
            return calc_batch(f"call_{index}")
        raise ModelTimeoutError("服务挂了")

    model = LambdaModel(handler)
    runtime = AgentRuntime(model, make_registry(), make_settings(max_tool_rounds=2, model_max_retries=0))
    result = runtime.run("一直算")

    assert len(model.requests) == 3
    assert result.termination_reason == "max_steps_exhausted"
    assert result.answer == STEP_EXHAUSTED_MESSAGE


def test_unexpected_model_exception_is_reported_as_model_error(make_settings):
    def handler(messages, tools, index):
        raise ValueError("boom")

    model = LambdaModel(handler)
    result = AgentRuntime(model, make_registry(), make_settings(model_max_retries=3)).run("你好")

    assert len(model.requests) == 1
    assert result.termination_reason == "model_error"
    assert "ValueError" in result.answer


def test_tool_timeout_becomes_failed_result(make_settings):
    registry = make_registry()

    def slow(arguments, context):
        time.sleep(0.3)
        return "done"

    registry.register(
        ToolSpec(
            name="slow",
            description="慢工具",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=slow,
        )
    )
    model = ScriptedModel(
        [
            ToolCallBatch(calls=(ToolCall(id="c1", name="slow", arguments={}),)),
            FinalAnswer("超时了"),
        ]
    )
    runtime = AgentRuntime(model, registry, make_settings(tool_timeout_seconds=0.05))

    result = runtime.run("调用慢工具")

    payload = last_tool_payload(model)
    assert payload["ok"] is False
    assert payload["error_type"] == "ToolTimeoutError"
    assert "超时" in payload["error"]
    assert result.termination_reason == "final_answer"


def test_tool_output_is_limited_and_truncated_payload_is_valid_json(make_settings):
    registry = make_registry()
    registry.register(
        ToolSpec(
            name="big",
            description="返回很长的文本",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda arguments, context: "x" * 5000,
        )
    )
    model = ScriptedModel(
        [
            ToolCallBatch(calls=(ToolCall(id="big-1", name="big", arguments={}),)),
            FinalAnswer("完成"),
        ]
    )
    runtime = AgentRuntime(model, registry, make_settings(tool_output_max_chars=200))

    result = runtime.run("返回长文本")

    content = model.requests[1]["messages"][-1].content
    assert len(content) <= 200
    payload = json.loads(content)
    assert payload["ok"] is True
    assert payload["truncated"] is True
    assert "result" not in payload
    assert isinstance(payload["preview"], str)
    result_event = next(e for e in result.trace.events if e["event"] == "tool_result")
    assert result_event["truncated"] is True
    assert result_event["output_chars"] <= 200


def test_empty_or_duplicate_tool_call_ids_are_normalized(make_settings):
    batch = ToolCallBatch(
        calls=(
            ToolCall(id="", name="calculator", arguments={"expression": "1 + 1"}),
            ToolCall(id="dup", name="calculator", arguments={"expression": "2 + 2"}),
            ToolCall(id="dup", name="calculator", arguments={"expression": "3 + 3"}),
        )
    )
    model = ScriptedModel([batch, FinalAnswer("完成")])
    result = AgentRuntime(model, make_registry(), make_settings()).run("算三个")

    second_context = model.requests[1]["messages"]
    assistant = second_context[2]
    tool_messages = second_context[3:]
    call_ids = [call.id for call in assistant.tool_calls]
    assert len(call_ids) == 3
    assert all(call_ids)
    assert len(set(call_ids)) == 3
    assert [m.tool_call_id for m in tool_messages] == call_ids
    assert "tool_call_ids_normalized" in event_names(result)


def test_runtime_uses_given_context_prefix_and_reports_only_new_messages(make_settings):
    from chatagent import Message

    prefix = [
        Message(role="system", content="规则"),
        Message(role="user", content="旧问题"),
        Message(role="assistant", content="旧答复"),
    ]
    model = ScriptedModel([FinalAnswer("新答复")])
    result = AgentRuntime(model, make_registry(), make_settings()).run(
        "新问题", context_prefix=prefix, session_id="w1"
    )

    context = model.requests[0]["messages"]
    assert [m.content for m in context] == ["规则", "旧问题", "旧答复", "新问题"]
    assert [m.role for m in result.messages] == ["user", "assistant"]
    assert result.messages[1].content == "新答复"
    assert result.session_id == "w1"
