from __future__ import annotations

from typing import Any, Callable

from chatagent import FinalAnswer, ToolCall, ToolCallBatch, build_service, messages_chars


class MemoryModel:
    """测试用假模型：能回答普通问题，也能“扮演”摘要模型。

    通过系统提示是否包含「会话记忆压缩器」来区分摘要调用（摘要提示词来自 context.py）。
    """

    def __init__(
        self,
        *,
        summary_reply: str | None = None,
        summary_error: Exception | None = None,
        chat_reply: Callable[[list[Any]], Any] | None = None,
    ) -> None:
        self.summary_reply = summary_reply
        self.summary_error = summary_error
        self.chat_reply = chat_reply
        self.summary_calls = 0
        self.summary_requests: list[list[Any]] = []
        self.chat_requests: list[list[Any]] = []

    def complete(self, messages, tools):
        messages = list(messages)
        is_summary = not tools and bool(messages) and "会话记忆压缩器" in messages[0].content
        if is_summary:
            self.summary_calls += 1
            self.summary_requests.append(messages)
            if self.summary_error is not None:
                raise self.summary_error
            return FinalAnswer(self.summary_reply or "历史摘要内容")
        self.chat_requests.append(messages)
        if self.chat_reply is not None:
            return self.chat_reply(messages)
        last_user = [m.content for m in messages if m.role == "user"][-1]
        return FinalAnswer("收到：" + last_user[:20])


def _text(messages) -> str:
    return "\n".join(message.content for message in messages)


def _assert_tool_calls_are_paired(messages) -> None:
    """每个 assistant 工具调用后必须紧跟对应工具结果，不能只剩一半。"""
    pending: set[str] = set()
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            assert not pending, "上一批工具调用还没有全部拿到结果"
            pending = {call.id for call in message.tool_calls}
        elif message.role == "tool":
            assert message.tool_call_id in pending, "工具结果没有对应的调用"
            pending.remove(message.tool_call_id)
        else:
            assert not pending, "工具调用与结果之间夹了别的消息"
    assert not pending, "工具调用没有结果"


def test_old_fact_remains_answerable_via_summary_and_pointer_advances(make_settings):
    model = MemoryModel(
        summary_reply="用户曾要求记住一个暗号：蓝鲸。",
        chat_reply=None,
    )

    def chat_reply(messages):
        last_user = [m.content for m in messages if m.role == "user"][-1]
        if "暗号是什么" in last_user:
            return FinalAnswer("蓝鲸" if "蓝鲸" in _text(messages) else "不知道")
        return FinalAnswer("收到。")

    model.chat_reply = chat_reply
    settings = make_settings(
        keep_recent_turns=2,
        context_max_chars=4000,
        context_reserved_chars=1000,
        summary_max_chars=200,
        summary_input_max_chars=2000,
        system_prompt="你是测试助手。",
    )
    svc = build_service(settings, model=model)
    session_id = svc.ensure_session("s")

    r1 = svc.send_message(session_id, "记住，暗号是蓝鲸。")
    r2 = svc.send_message(session_id, "第二个问题")
    assert r1.termination_reason == "final_answer"
    assert model.summary_calls == 0  # 2 个轮次 ≤ 保留上限，不做摘要

    r3 = svc.send_message(session_id, "第三个问题")
    assert r3.termination_reason == "final_answer"
    assert model.summary_calls == 0  # 仍是 2 个轮次，原文预算也够

    r4 = svc.send_message(session_id, "暗号是什么？")
    assert r4.answer == "蓝鲸"  # 第一轮原文已不在上下文，但摘要里还有这个事实
    assert model.summary_calls == 1

    latest_request = model.chat_requests[-1]
    assert "[历史摘要]" in latest_request[0].content
    assert "蓝鲸" in latest_request[0].content
    texts = [m.content for m in latest_request]
    assert "第二个问题" in texts  # 最近完整轮次保留原文
    assert "第三个问题" in texts
    raw_history = _text(svc.history(session_id))
    assert "记住，暗号是蓝鲸。" in raw_history  # 原始消息仍在数据库里
    first_summary_input = model.summary_requests[0][1].content
    assert "记住，暗号是蓝鲸。" in first_summary_input  # 摘要输入包含旧原文

    # 下一轮再次压缩时：复用旧摘要 + 只总结新的旧轮次，不重新总结第一轮原文
    svc.send_message(session_id, "第五个问题")
    assert model.summary_calls == 2
    second_summary_input = model.summary_requests[1][1].content
    assert "蓝鲸" in second_summary_input
    assert "用户曾要求记住一个暗号" in second_summary_input  # 旧摘要被复用
    assert "记住，暗号是蓝鲸。" not in second_summary_input

    latest = svc.storage.latest_summary(session_id)
    assert latest is not None
    assert latest.ok is True
    assert latest.through_run_id == r2.run_id  # 摘要指针推进到第二轮结束
    svc.close()


def test_compaction_never_splits_tool_call_and_result(make_settings):
    counter = {"n": 0}

    def chat_reply(messages):
        last = messages[-1]
        if last.role == "user":
            if "算" in last.content:
                counter["n"] += 1
                return ToolCallBatch(
                    calls=(
                        ToolCall(
                            id=f"call_{counter['n']}",
                            name="calculator",
                            arguments={"expression": "1 + 1"},
                        ),
                    )
                )
            return FinalAnswer("普通答复")
        if last.role == "tool":
            return FinalAnswer("算好了")
        raise AssertionError("不该走到这里")

    model = MemoryModel(summary_reply="历史摘要内容", chat_reply=chat_reply)
    settings = make_settings(
        keep_recent_turns=1,
        context_max_chars=6000,
        context_reserved_chars=1000,
        summary_max_chars=200,
        summary_input_max_chars=2000,
        system_prompt="你是测试助手。",
    )
    svc = build_service(settings, model=model)
    session_id = svc.ensure_session("s")

    svc.send_message(session_id, "普通对话")  # 第 1 轮：纯对话
    tool_result = svc.send_message(session_id, "算一下 1+1")  # 第 2 轮：带工具
    assert tool_result.termination_reason == "final_answer"
    assert model.summary_calls == 0

    svc.send_message(session_id, "第三个问题")  # 触发压缩：第 1 轮进摘要，第 2 轮（工具）完整保留

    assert model.summary_calls == 1
    context = model.chat_requests[-1]
    _assert_tool_calls_are_paired(context)
    # 保留的带工具轮次包含完整的调用、结果和最终答复
    assert any(m.role == "tool" and m.name == "calculator" for m in context)
    assert any(m.content == "算好了" for m in context)
    # 第 1 轮原文已不在上下文（摘要只返回固定文字，不含它）
    assert "普通对话" not in [m.content for m in context]

    # 下一轮压缩会把带工具的轮次整体送进摘要：摘要输入里能同时看到调用与结果
    svc.send_message(session_id, "第四个问题")
    assert model.summary_calls == 2
    summary_input = model.summary_requests[1][1].content
    assert "助手调用工具：calculator" in summary_input
    assert "工具结果（calculator）" in summary_input
    assert "1 + 1" in summary_input
    assert "算好了" in summary_input
    assert "普通对话" not in summary_input  # 已进旧摘要或早已省略的原文不重复出现
    # 原始历史的工具调用/结果均仍在
    raw_messages = svc.history(session_id)
    assert any(m.role == "tool" and m.name == "calculator" for m in raw_messages)
    assert any(m.role == "assistant" and m.tool_calls for m in raw_messages)
    for request in model.chat_requests:
        _assert_tool_calls_are_paired(request)
    svc.close()


def test_summary_failure_degrades_and_session_stays_usable(make_settings):
    model = MemoryModel(summary_error=RuntimeError("summarizer down"))
    settings = make_settings(
        keep_recent_turns=1,
        context_max_chars=4000,
        context_reserved_chars=1000,
        summary_max_chars=200,
        summary_input_max_chars=2000,
        system_prompt="你是测试助手。",
    )
    svc = build_service(settings, model=model)
    session_id = svc.ensure_session("s")

    svc.send_message(session_id, "第一句")
    svc.send_message(session_id, "第二句")
    assert model.summary_calls == 0

    result = svc.send_message(session_id, "第三句")  # 压缩失败也必须正常完成本轮
    assert result.termination_reason == "final_answer"
    assert model.summary_calls == 1
    compact_event = next(e for e in result.trace.events if e["event"] == "history_compacted")
    assert compact_event["ok"] is False
    assert "RuntimeError" in compact_event["error"]
    latest = svc.storage.latest_summary(session_id)
    assert latest is not None and latest.ok is False
    assert "摘要生成失败" in latest.summary
    raw_history = _text(svc.history(session_id))
    assert "第一句" in raw_history  # 降级只影响模型上下文，原始记录还在
    # 旧原文确实被截断了
    assert "第一句" not in [m.content for m in model.chat_requests[-1]]

    # 下一轮照常工作：复用降级摘要 + 只压缩新的旧轮次
    fourth = svc.send_message(session_id, "第四句")
    assert fourth.termination_reason == "final_answer"
    assert model.summary_calls == 2
    second_input = model.summary_requests[1][1].content
    assert "摘要生成失败" in second_input  # 上一次的降级说明被带上
    assert "第二句" in second_input
    assert "第一句" not in second_input
    svc.close()


def test_context_and_requests_stay_within_budget_under_small_window(make_settings):
    model = MemoryModel(
        summary_reply="摘要：" + "要" * 90,
        chat_reply=lambda messages: FinalAnswer(
            [m.content for m in messages if m.role == "user"][-1] + "的答复：" + "说明" * 70
        ),
    )
    settings = make_settings(
        keep_recent_turns=4,
        context_max_chars=900,
        context_reserved_chars=350,
        summary_max_chars=100,
        summary_input_max_chars=300,
        system_prompt="你是测试助手。",
    )
    svc = build_service(settings, model=model)
    session_id = svc.ensure_session("s")

    results = [svc.send_message(session_id, f"问题{i}") for i in range(1, 9)]
    assert all(result.termination_reason == "final_answer" for result in results)
    assert model.summary_calls >= 1

    # 1) 每次真正发给模型的请求都不超过硬上限
    for request in model.chat_requests:
        assert messages_chars(request) <= settings.context_max_chars
    # 2) 每次构建的上下文都在提示词预算内
    context_built = [
        event for result in results for event in result.trace.events if event["event"] == "context_built"
    ]
    assert context_built
    for event in context_built:
        assert event["chars"] <= event["budget_chars"] == settings.context_prompt_budget_chars
    # 3) 确实发生了压缩，且摘要输入也受限
    assert any(
        event["event"] == "history_compacted" and event["ok"]
        for result in results
        for event in result.trace.events
    )
    for request in model.summary_requests:
        assert len(request[1].content) <= settings.summary_input_max_chars
    svc.close()
