from __future__ import annotations

import copy

import pytest
from jsonschema import SchemaError

from chatagent import (
    CalculatorError,
    SearchError,
    TodoError,
    ToolContext,
    ToolRegistry,
    ToolSpec,
    WeatherError,
    calculate,
    calculator_tool,
    search_mock,
    search_tool,
    todo_tool,
    weather_tool,
)
from chatagent.storage import Storage
from chatagent.weather import get_weather


def call_tool(spec: ToolSpec, arguments: dict, session_id: str = "s1"):
    """直接调用工具 handler（Runtime 会负责给它包上 {"ok": ...}）。"""
    return spec.handler(arguments, ToolContext(session_id=session_id, run_id="run-test"))


# ───────────────────────────── calculator ─────────────────────────────


@pytest.mark.parametrize(
    "expression, expected",
    [("2 + 3 * 4", 14), ("(2 + 3) * 4", 20), ("7 // 2", 3), ("-3 + 5", 2), ("10 % 3", 1)],
)
def test_calculator_evaluates_arithmetic(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('echo pwned')", "2 ** 8", "x + 1", "1 / 0", "", "1 +", "[1, 2]"],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(expression):
    with pytest.raises(CalculatorError):
        calculate(expression)


def test_calculator_rejects_overlong_expression_and_overflow():
    with pytest.raises(CalculatorError, match="过长"):
        calculate("1 + " * 100 + "1")
    with pytest.raises(CalculatorError):
        calculate("1e308 * 10")


def test_calculator_tool_handler_works_without_session_state():
    result = call_tool(calculator_tool(), {"expression": "(1 + 2) * 3"})
    assert result == 9


# ───────────────────────────── search（mock） ─────────────────────────────


def test_search_mock_is_deterministic_relevant_and_clearly_marked():
    first = search_mock("SQLite")
    second = search_mock("sqlite")
    assert first["results"] == second["results"]
    assert first["source"] == second["source"] == "mock"
    assert first["source"] == "mock"
    assert "模拟" in first["note"] and "不是真实" in first["note"]
    assert first["count"] == len(first["results"]) >= 1
    assert any("SQLite" in result["snippet"] for result in first["results"])

    limited = search_mock("SQLite", limit=1)
    assert limited["count"] == 1
    assert limited["results"] == first["results"][:1]
    assert search_mock("完全不存在的主题xyz")["results"] == []

    via_tool = call_tool(search_tool(), {"query": "上下文压缩", "limit": 2})
    assert via_tool["source"] == "mock"
    assert via_tool["count"] >= 1
    assert any("摘要" in result["snippet"] for result in via_tool["results"])


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"query": ""}, "不能为空"),
        ({"query": "x" * 201}, "过长"),
        ({"query": "SQLite", "limit": 0}, "limit"),
        ({"query": "SQLite", "limit": 6}, "limit"),
    ],
)
def test_search_rejects_invalid_arguments(arguments, message):
    spec = search_tool()
    with pytest.raises(SearchError, match=message):
        call_tool(spec, arguments)


def test_search_schema_has_mock_description_and_no_extra_fields():
    spec = search_tool()
    assert spec.name == "search"
    assert "mock" in spec.description
    assert "不是联网" in spec.description
    assert spec.parameters["additionalProperties"] is False
    assert spec.parameters["required"] == ["query"]


# ───────────────────────────── weather（mock） ─────────────────────────────


def test_weather_mock_is_deterministic_and_clearly_marked_as_mock():
    first = get_weather("北京")
    second = get_weather("beijing")
    assert first == second
    assert first["city"] == "北京"
    assert first["source"] == "mock"
    assert "mock" in first["note"].lower() or "模拟" in first["note"]
    assert get_weather("北京市") == first

    via_tool = call_tool(weather_tool(), {"city": "上海"})
    assert via_tool["city"] == "上海"
    assert via_tool["source"] == "mock"


def test_weather_unknown_city_is_a_tool_error():
    with pytest.raises(WeatherError, match="mock"):
        get_weather("不存在的城市")
    with pytest.raises(WeatherError):
        call_tool(weather_tool(), {"city": "不存在的城市"})


def test_weather_tool_description_declares_mock():
    spec = weather_tool()
    assert "mock" in spec.description
    assert "不是真实天气" in spec.description
    assert spec.parameters["additionalProperties"] is False


# ───────────────────────────── todo ─────────────────────────────


def test_todo_add_list_update_complete_reopen_delete(project_tmp_path):
    storage = Storage(project_tmp_path / "todos.db")
    storage.ensure_session("s1")
    spec = todo_tool(storage)

    added = call_tool(spec, {"action": "add", "title": "买牛奶", "due": "周五"})
    todo = added["todo"]
    todo_id = todo["id"]
    assert todo["title"] == "买牛奶"
    assert todo["due"] == "周五"
    assert todo["done"] is False
    assert "session_id" not in todo  # 不向模型暴露内部作用域

    listed = call_tool(spec, {"action": "list"})
    assert listed["count"] == 1
    assert listed["todos"][0]["id"] == todo_id

    updated = call_tool(
        spec, {"action": "update", "todo_id": todo_id, "title": "买牛奶和面包"}
    )["todo"]
    assert updated["title"] == "买牛奶和面包"
    assert updated["due"] == "周五"  # 没传 due 时保持原值

    completed = call_tool(spec, {"action": "complete", "todo_id": todo_id})["todo"]
    assert completed["done"] is True
    assert call_tool(spec, {"action": "list", "include_completed": False})["count"] == 0
    assert call_tool(spec, {"action": "list"})["count"] == 1

    reopened = call_tool(spec, {"action": "reopen", "todo_id": todo_id})["todo"]
    assert reopened["done"] is False

    cleared = call_tool(spec, {"action": "update", "todo_id": todo_id, "due": ""})["todo"]
    assert cleared["due"] is None

    assert call_tool(spec, {"action": "delete", "todo_id": todo_id}) == {"deleted": todo_id}
    assert call_tool(spec, {"action": "list"})["count"] == 0
    storage.close()


def test_todo_is_isolated_by_session(project_tmp_path):
    storage = Storage(project_tmp_path / "todos.db")
    storage.ensure_session("w1")
    storage.ensure_session("w2")
    spec = todo_tool(storage)

    todo = call_tool(spec, {"action": "add", "title": "窗口 1 的待办"}, session_id="w1")["todo"]
    assert call_tool(spec, {"action": "list"}, session_id="w2") == {"todos": [], "count": 0}

    with pytest.raises(TodoError, match="不存在"):
        call_tool(spec, {"action": "complete", "todo_id": todo["id"]}, session_id="w2")
    with pytest.raises(TodoError, match="不存在"):
        call_tool(spec, {"action": "delete", "todo_id": todo["id"]}, session_id="w2")

    # 其他会话的尝试不影响 w1 的待办
    assert call_tool(spec, {"action": "list"}, session_id="w1")["count"] == 1
    assert call_tool(spec, {"action": "list"}, session_id="w1")["todos"][0]["done"] is False
    storage.close()


def test_todo_requires_expected_fields(project_tmp_path):
    storage = Storage(":memory:")
    storage.ensure_session("s1")
    spec = todo_tool(storage)
    with pytest.raises(TodoError):
        call_tool(spec, {"action": "add"})
    with pytest.raises(TodoError):
        call_tool(spec, {"action": "add", "title": "   "})
    with pytest.raises(TodoError):
        call_tool(spec, {"action": "complete"})
    with pytest.raises(TodoError):
        call_tool(spec, {"action": "update", "todo_id": 1})
    with pytest.raises(TodoError, match="不存在"):
        call_tool(spec, {"action": "complete", "todo_id": 999})


def test_todo_persists_across_storage_restart(project_tmp_path):
    db_path = project_tmp_path / "persist.db"
    storage = Storage(db_path)
    storage.ensure_session("s1")
    spec = todo_tool(storage)
    todo_id = call_tool(spec, {"action": "add", "title": "重启后还在"})["todo"]["id"]
    call_tool(spec, {"action": "complete", "todo_id": todo_id})
    storage.close()

    reopened = Storage(db_path)
    new_spec = todo_tool(reopened)
    listed = call_tool(new_spec, {"action": "list"})
    assert listed["count"] == 1
    assert listed["todos"][0]["title"] == "重启后还在"
    assert listed["todos"][0]["done"] is True
    reopened.close()


def test_todo_schema_hides_session_id_and_rejects_model_override(project_tmp_path):
    storage = Storage(project_tmp_path / "todos.db")
    registry = ToolRegistry()
    spec = todo_tool(storage)
    registry.register(spec)

    assert "session_id" not in spec.parameters["properties"]
    assert registry.validate_arguments(spec, {"action": "add", "title": "x"}) is None

    error = registry.validate_arguments(
        spec, {"action": "add", "title": "x", "session_id": "w2"}
    )
    assert error is not None and "session_id" in error
    assert registry.validate_arguments(spec, {"action": "explode"}) is not None
    storage.close()


# ───────────────────────────── 注册表 ─────────────────────────────


def test_registry_rejects_duplicate_names_and_bad_specs():
    registry = ToolRegistry()
    registry.register(calculator_tool())
    with pytest.raises(ValueError, match="重复"):
        registry.register(calculator_tool())
    with pytest.raises(ValueError, match="工具名不合法"):
        registry.register(
            ToolSpec(
                name="bad name",
                description="x",
                parameters={"type": "object", "properties": {}},
                handler=lambda arguments, context: None,
            )
        )
    with pytest.raises(ValueError, match="object"):
        registry.register(
            ToolSpec(
                name="not_object",
                description="x",
                parameters={"type": "string"},
                handler=lambda arguments, context: None,
            )
        )
    with pytest.raises(SchemaError):
        registry.register(
            ToolSpec(
                name="bad_schema",
                description="x",
                parameters={"type": "object", "properties": {"x": {"type": "nope"}}},
                handler=lambda arguments, context: None,
            )
        )


def test_registry_definitions_are_a_defensive_copy():
    registry = ToolRegistry()
    registry.register(calculator_tool())
    offered = registry.definitions()
    offered[0]["name"] = "被调用方改坏了"
    offered[0]["parameters"]["properties"]["expression"]["type"] = "integer"

    fresh = registry.definitions()
    assert fresh[0]["name"] == "calculator"
    assert fresh[0]["parameters"]["properties"]["expression"]["type"] == "string"
    assert copy.deepcopy(fresh) == fresh
