from __future__ import annotations

import json
import threading
import time

import pytest

from chatagent import (
    FinalAnswer,
    ScriptedModel,
    ToolCall,
    ToolCallBatch,
    build_service,
)
from support import LambdaModel, build_test_service, service_settings


def test_history_and_todos_survive_restart(project_tmp_path):
    svc1 = build_test_service(project_tmp_path, ScriptedModel([FinalAnswer("记住：暗号是蓝鲸。")]))
    session_id = svc1.ensure_session("w1", "窗口1")
    first = svc1.send_message(session_id, "记住，暗号是蓝鲸。")
    assert first.termination_reason == "final_answer"
    svc1.close()

    def reply(messages, tools, index):
        seen = "\n".join(message.content for message in messages)
        return FinalAnswer("蓝鲸" if "蓝鲸" in seen else "不知道")

    model2 = LambdaModel(reply)
    svc2 = build_test_service(project_tmp_path, model2)
    second = svc2.send_message("w1", "暗号是什么？")

    assert second.answer == "蓝鲸"
    assert [m.role for m in model2.requests[0]["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert model2.requests[0]["messages"][1].content == "记住，暗号是蓝鲸。"
    assert [m.role for m in svc2.history("w1")] == ["user", "assistant", "user", "assistant"]

    runs = svc2.runs("w1")
    assert len(runs) == 2
    assert all(run.status == "finished" and run.finished_at for run in runs)
    assert json.loads(runs[0].trace_json)[-1]["termination_reason"] == "final_answer"
    assert svc2.get_session("w1").title == "窗口1"
    svc2.close()


def test_two_sessions_do_not_mix_history_or_todos(project_tmp_path):
    settings = service_settings(project_tmp_path)
    model1 = ScriptedModel(
        [
            ToolCallBatch(
                calls=(
                    ToolCall(
                        id="add1",
                        name="todo",
                        arguments={"action": "add", "title": "窗口1的待办"},
                    ),
                )
            ),
            FinalAnswer("窗口1已记下"),
        ]
    )
    model2 = ScriptedModel(
        [
            ToolCallBatch(calls=(ToolCall(id="list1", name="todo", arguments={"action": "list"}),)),
            FinalAnswer("窗口2没有待办"),
            ToolCallBatch(
                calls=(
                    ToolCall(
                        id="add2",
                        name="todo",
                        arguments={"action": "add", "title": "窗口2的待办"},
                    ),
                )
            ),
            FinalAnswer("窗口2已记下"),
        ]
    )
    svc1 = build_service(settings, model=model1)
    svc2 = build_service(settings, model=model2)
    try:
        svc1.ensure_session("w1", "窗口1")
        svc2.ensure_session("w2", "窗口2")

        r1 = svc1.send_message("w1", "帮我记一个待办：窗口1的待办")
        assert r1.answer == "窗口1已记下"

        r2 = svc2.send_message("w2", "查看我的待办")
        assert r2.answer == "窗口2没有待办"
        payload = json.loads(model2.requests[1]["messages"][-1].content)
        assert payload["ok"] is True
        assert payload["result"] == {"todos": [], "count": 0}
        assert "窗口1" not in "\n".join(m.content for m in model2.requests[0]["messages"])

        r3 = svc2.send_message("w2", "帮我记一个待办：窗口2的待办")
        assert r3.answer == "窗口2已记下"

        assert [t.title for t in svc1.todos("w1")] == ["窗口1的待办"]
        assert [t.title for t in svc2.todos("w2")] == ["窗口2的待办"]
        assert "窗口1" not in "\n".join(m.content for m in svc2.history("w2"))
        assert "窗口2" not in "\n".join(m.content for m in svc1.history("w1"))
    finally:
        svc1.close()
        svc2.close()


def test_pure_chat_follow_up_includes_recent_history(project_tmp_path):
    model = ScriptedModel([FinalAnswer("记住了，你叫小明。"), FinalAnswer("你叫小明。")])
    svc = build_test_service(project_tmp_path, model)
    session_id = svc.ensure_session("chat")

    svc.send_message(session_id, "我叫小明。")
    result = svc.send_message(session_id, "我叫什么？")

    assert result.answer == "你叫小明。"
    second_context = model.requests[1]["messages"]
    assert [m.role for m in second_context] == ["system", "user", "assistant", "user"]
    assert second_context[1].content == "我叫小明。"
    assert second_context[2].content == "记住了，你叫小明。"
    assert second_context[3].content == "我叫什么？"
    svc.close()


def test_tool_follow_up_keeps_previous_tool_call_and_result(project_tmp_path):
    model = ScriptedModel(
        [
            ToolCallBatch(
                calls=(
                    ToolCall(id="add1", name="todo", arguments={"action": "add", "title": "买牛奶"}),
                )
            ),
            FinalAnswer("已添加"),
            ToolCallBatch(
                calls=(
                    ToolCall(
                        id="upd1",
                        name="todo",
                        arguments={"action": "update", "todo_id": 1, "due": "周五"},
                    ),
                )
            ),
            FinalAnswer("已改到周五"),
        ]
    )
    svc = build_test_service(project_tmp_path, model)
    session_id = svc.ensure_session("w1")

    svc.send_message(session_id, "帮我记一个待办：买牛奶")
    assert svc.todos(session_id)[0].id == 1  # 全新数据库从 1 开始
    result = svc.send_message(session_id, "把刚才那个待办改到周五")

    assert result.answer == "已改到周五"
    context = model.requests[2]["messages"]
    assert [m.role for m in context] == ["system", "user", "assistant", "tool", "assistant", "user"]
    # 以前的工具调用参数与工具结果都还在上下文中
    assert context[1].content == "帮我记一个待办：买牛奶"
    assert context[2].tool_calls[0].arguments == {"action": "add", "title": "买牛奶"}
    payload = json.loads(context[3].content)
    assert payload["ok"] is True
    assert payload["result"]["todo"]["id"] == 1
    assert payload["result"]["todo"]["title"] == "买牛奶"
    # “把刚才那个待办改到周五”确实改了同一条待办
    assert svc.todos(session_id)[0].due == "周五"
    svc.close()


def test_same_session_concurrent_requests_are_serialized(project_tmp_path):
    state = {"active": 0, "max_active": 0}
    state_lock = threading.Lock()

    def handler(messages, tools, index):
        with state_lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        time.sleep(0.08)
        user_text = [m.content for m in messages if m.role == "user"][-1]
        with state_lock:
            state["active"] -= 1
        return FinalAnswer(f"回复：{user_text}")

    svc = build_test_service(project_tmp_path, LambdaModel(handler))
    session_id = svc.ensure_session("same")
    start_barrier = threading.Barrier(2, timeout=3)
    results: dict[str, object] = {}

    def worker(text: str) -> None:
        start_barrier.wait()
        results[text] = svc.send_message(session_id, text)

    threads = [threading.Thread(target=worker, args=(text,)) for text in ("第一条", "第二条")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert state["max_active"] == 1  # 同一会话的两条 Run 没有同时在模型里穿插
    history = svc.history(session_id)
    assert [m.role for m in history] == ["user", "assistant", "user", "assistant"]
    for index in (0, 2):
        assert history[index + 1].content == f"回复：{history[index].content}"
    assert set(results) == {"第一条", "第二条"}
    assert len(svc.runs(session_id)) == 2
    svc.close()


def test_new_session_ids_and_session_listing(project_tmp_path):
    svc = build_test_service(project_tmp_path, ScriptedModel([FinalAnswer("你好")]))
    session_id = svc.ensure_session(None, "新窗口")
    assert session_id.startswith("s-")
    assert svc.get_session(session_id).title == "新窗口"

    # 对已存在的会话再次 ensure 不会覆盖标题，也不会生成新 ID
    assert svc.ensure_session(session_id, "别的标题") == session_id
    assert svc.get_session(session_id).title == "新窗口"

    listed = svc.list_sessions()
    assert [s.id for s in listed] == [session_id]
    assert listed[0].run_count == 0

    svc.send_message(session_id, "你好")
    assert svc.list_sessions()[0].run_count == 1
    svc.close()


def test_internal_error_is_recorded_and_session_stays_usable(project_tmp_path):
    svc = build_test_service(project_tmp_path, ScriptedModel([FinalAnswer("恢复正常")]))
    session_id = svc.ensure_session("s")
    original_build = svc.context_manager.build

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    svc.context_manager.build = boom  # type: ignore[method-assign]
    result = svc.send_message(session_id, "你好")

    assert result.termination_reason == "internal_error"
    assert "内部错误" in result.answer
    run = svc.runs(session_id)[0]
    assert run.status == "finished"
    assert run.termination_reason == "internal_error"
    assert any(e["event"] == "run_failed" for e in result.trace.events)

    svc.context_manager.build = original_build  # type: ignore[method-assign]
    second = svc.send_message(session_id, "再来一次")
    assert second.termination_reason == "final_answer"
    assert second.answer == "恢复正常"
    assert [m.role for m in svc.history(session_id)] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    svc.close()


def test_empty_input_is_rejected_and_api_key_never_enters_trace(project_tmp_path):
    svc = build_test_service(
        project_tmp_path, ScriptedModel([FinalAnswer("ok")]), api_key="sk-super-secret-for-test"
    )
    session_id = svc.ensure_session("s")

    with pytest.raises(ValueError):
        svc.send_message(session_id, "   ")
    assert svc.runs(session_id) == []

    result = svc.send_message(session_id, "你好")
    assert "sk-super-secret-for-test" not in result.trace.to_json()
    assert "sk-super-secret-for-test" not in svc.runs(session_id)[0].trace_json
    svc.close()
