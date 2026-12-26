"""可选的真实模型端到端验证：默认跳过，不消耗 API 额度。

启用方式：在本地 .env（或环境变量）中同时设置 ``CHATAGENT_RUN_REAL_MODEL=1`` 和有效的
``DEEPSEEK_API_KEY``。测试会创建临时 SQLite 文件，不会碰正式数据库。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from chatagent import build_service, load_settings

SETTINGS = load_settings(Path(__file__).resolve().parents[1] / ".env")
RUN_REAL = SETTINGS.run_real_model_tests and bool(SETTINGS.api_key.strip())

pytestmark = pytest.mark.skipif(
    not RUN_REAL,
    reason=(
        "可选的真实模型测试：在本地 .env 或环境变量中设置 "
        "CHATAGENT_RUN_REAL_MODEL=1 与 DEEPSEEK_API_KEY 后启用"
    ),
)


def _real_service(project_tmp_path):
    settings = replace(SETTINGS, database_path=str(project_tmp_path / "real-model.db"))
    return build_service(settings)


def test_real_model_autonomously_calls_calculator(project_tmp_path):
    service = _real_service(project_tmp_path)
    try:
        session_id = service.ensure_session("real-calculator")
        result = service.send_message(
            session_id,
            "请必须调用 calculator 工具计算 123456789 * 987654321，然后告诉我结果。",
        )
    finally:
        service.close()

    assert result.termination_reason == "final_answer"
    tool_results = [event for event in result.trace.events if event["event"] == "tool_result"]
    assert tool_results, "真实模型没有调用 calculator，无法证明工具调用链路"
    assert any(event["tool"] == "calculator" and event["ok"] for event in tool_results)
    assert "121932631112635269" in result.answer


def test_real_model_uses_weather_mock_and_todo(project_tmp_path):
    service = _real_service(project_tmp_path)
    try:
        session_id = service.ensure_session("real-tools")
        result = service.send_message(
            session_id,
            "请依次使用工具完成：1) 用 weather 查北京的模拟天气；2) 用 todo 添加待办"
            "「复习 Agent 验收」；3) 用 todo 查询当前会话的待办。"
            "最后用中文简要总结，并说明天气是 mock 数据。",
        )
        todos = service.todos(session_id)
    finally:
        service.close()

    assert result.termination_reason == "final_answer"
    tool_events = [
        event
        for event in result.trace.events
        if event["event"] == "tool_validation" and event["ok"]
    ]
    used = {event["tool"] for event in tool_events}
    assert {"weather", "todo"} <= used
    assert any("复习 Agent 验收" in todo.title for todo in todos)
    assert "mock" in result.answer.lower() or "模拟" in result.answer


def test_real_model_autonomously_calls_mock_search(project_tmp_path):
    service = _real_service(project_tmp_path)
    try:
        session_id = service.ensure_session("real-search")
        result = service.send_message(
            session_id,
            "请必须调用 search 工具，用关键词 SQLite 搜索本地固定资料，"
            "再用一句中文说明查到了什么，并注明这是模拟搜索、不是联网搜索。",
        )
    finally:
        service.close()

    assert result.termination_reason == "final_answer"
    tool_results = [event for event in result.trace.events if event["event"] == "tool_result"]
    assert any(event["tool"] == "search" and event["ok"] for event in tool_results)
    assert "SQLite" in result.answer
    assert "mock" in result.answer.lower() or "模拟" in result.answer
