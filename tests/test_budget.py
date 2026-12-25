from __future__ import annotations

import json

from chatagent import FinalAnswer, Message, ToolCall, calculator_tool
from chatagent.budget import (
    fit_messages_to_budget,
    message_chars,
    messages_chars,
    shrink_tool_content,
)
from chatagent.runtime import AgentRuntime


def test_message_chars_counts_content_and_tool_calls():
    plain = Message(role="user", content="你好")
    with_call = Message(
        role="assistant",
        tool_calls=(ToolCall(id="c1", name="calculator", arguments={"expression": "1+1"}),),
    )
    assert message_chars(plain) >= len("你好")
    assert message_chars(with_call) > message_chars(Message(role="assistant"))
    assert messages_chars([plain, with_call]) == message_chars(plain) + message_chars(with_call)


def test_shrink_tool_content_keeps_valid_json_and_ok_flag():
    original = json.dumps({"ok": True, "result": "x" * 500})
    shrunk = shrink_tool_content(original, 120)
    assert shrunk is not None
    assert len(shrunk) <= 120
    payload = json.loads(shrunk)
    assert payload["ok"] is True
    assert payload["truncated"] is True
    assert "x" in payload["preview"]


def test_fit_messages_to_budget_trims_tool_results_without_breaking_pairs():
    big_tool_result = json.dumps({"ok": True, "result": "y" * 2000})
    messages = [
        Message(role="system", content="规则"),
        Message(role="user", content="第一轮问题"),
        Message(
            role="assistant",
            tool_calls=(ToolCall(id="c1", name="calculator", arguments={"expression": "1+1"}),),
        ),
        Message(role="tool", content=big_tool_result, tool_call_id="c1", name="calculator"),
        Message(role="assistant", content="第一轮答复"),
        Message(role="user", content="第二轮问题"),
    ]
    before = messages_chars(messages)
    budget = before - 500

    result = fit_messages_to_budget(messages, budget)

    assert result.chars_after <= budget
    assert result.chars_before == before
    assert result.trimmed_tool_messages == 1
    assert len(result.messages) == len(messages)  # 不删除、不重排，工具调用与结果仍成对
    trimmed_tool = result.messages[3]
    assert trimmed_tool.tool_call_id == "c1"
    payload = json.loads(trimmed_tool.content)
    assert payload["ok"] is True
    assert payload["truncated"] is True
    # 旧工具结果先被牺牲，其他消息保持原样
    assert result.messages[4].content == "第一轮答复"
    assert result.messages[5].content == "第二轮问题"


def test_fit_messages_leaves_short_inputs_untouched():
    messages = [Message(role="user", content="短问题"), Message(role="assistant", content="短答复")]
    result = fit_messages_to_budget(messages, 10_000)
    assert result.messages == messages
    assert result.trimmed_tool_messages == 0
    assert result.trimmed_text_messages == 0


def test_worst_case_tool_results_are_trimmed_in_model_view_only(make_settings):
    """单轮很多工具结果把上下文撑爆时：模型看到的是裁剪后的副本，落库的原始消息不变。"""
    from chatagent import ToolCall, ToolCallBatch, ToolRegistry, ToolSpec

    registry = ToolRegistry()
    registry.register(calculator_tool())
    registry.register(
        ToolSpec(
            name="big",
            description="返回长文本",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda arguments, context: "z" * 1500,
        )
    )
    calls = tuple(
        ToolCall(id=f"big-{i}", name="big", arguments={}) for i in range(1, 4)
    )
    model_calls = []
    from support import LambdaModel

    def handler(messages, tools, index):
        model_calls.append(list(messages))
        if index == 0:
            return ToolCallBatch(calls=calls)
        return FinalAnswer("完成")

    model = LambdaModel(handler)
    settings = make_settings(
        tool_output_max_chars=1000,
        context_max_chars=1000,
        context_reserved_chars=300,
        system_prompt="规则",
    )
    runtime = AgentRuntime(model, registry, settings)
    result = runtime.run("调用三个大工具")

    assert messages_chars(result.messages) > settings.context_max_chars  # 原始消息仍然完整落库
    for request_messages in model_calls:
        assert messages_chars(request_messages) <= settings.context_max_chars
    assert any(e["event"] == "context_trimmed" for e in result.trace.events)
