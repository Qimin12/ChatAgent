from __future__ import annotations

from pathlib import Path

import pytest
from dotenv import dotenv_values

from chatagent import Settings, SettingsError, load_settings
from chatagent.config import DEFAULT_SYSTEM_PROMPT, ENV_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_env(path: Path, **values: str) -> Path:
    lines = [f"{ENV_NAMES[key]}={value}" for key, value in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_settings_reads_all_values_from_dotenv_file(project_tmp_path):
    env_file = project_tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# python-dotenv 会忽略注释行",
                "DEEPSEEK_API_KEY=test-key",
                "DEEPSEEK_BASE_URL=https://example.test/v1",
                "DEEPSEEK_MODEL=test-model",
                "MODEL_TEMPERATURE=0.3",
                "MODEL_MAX_OUTPUT_TOKENS=512",
                "MODEL_TIMEOUT_SECONDS=12.5",
                "MODEL_MAX_RETRIES=3",
                "MODEL_RETRY_BACKOFF_SECONDS=0",
                "MAX_TOOL_ROUNDS=2",
                "KEEP_RECENT_TURNS=2",
                "CONTEXT_MAX_CHARS=1000",
                "CONTEXT_RESERVED_CHARS=300",
                "SUMMARY_MAX_CHARS=120",
                "SUMMARY_INPUT_MAX_CHARS=900",
                "TOOL_TIMEOUT_SECONDS=0.5",
                "TOOL_OUTPUT_MAX_CHARS=300",
                "DATABASE_PATH=tmp/agent.db",
                "SYSTEM_PROMPT=你是测试助手。",
                "CHATAGENT_RUN_REAL_MODEL=1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file, environ={})

    assert settings.api_key == "test-key"
    assert settings.base_url == "https://example.test/v1"
    assert settings.model == "test-model"
    assert settings.temperature == pytest.approx(0.3)
    assert settings.max_output_tokens == 512
    assert settings.model_timeout_seconds == pytest.approx(12.5)
    assert settings.model_max_retries == 3
    assert settings.model_retry_backoff_seconds == 0
    assert settings.max_tool_rounds == 2
    assert settings.keep_recent_turns == 2
    assert settings.context_max_chars == 1000
    assert settings.context_reserved_chars == 300
    assert settings.context_prompt_budget_chars == 700
    assert settings.summary_max_chars == 120
    assert settings.summary_input_max_chars == 900
    assert settings.tool_timeout_seconds == pytest.approx(0.5)
    assert settings.tool_output_max_chars == 300
    assert settings.database_path == "tmp/agent.db"
    assert settings.system_prompt == "你是测试助手。"
    assert settings.run_real_model_tests is True


def test_environment_variables_override_the_dotenv_file(project_tmp_path):
    env_file = _write_env(project_tmp_path / ".env", max_tool_rounds="2", max_output_tokens="100")
    settings = load_settings(
        env_file,
        environ={"MAX_TOOL_ROUNDS": "5", "MODEL_MAX_OUTPUT_TOKENS": "256"},
    )
    assert settings.max_tool_rounds == 5
    assert settings.max_output_tokens == 256
    # 未在文件或环境变量里出现的项使用默认值
    assert settings.keep_recent_turns == 4


def test_blank_value_falls_back_to_default(project_tmp_path):
    env_file = project_tmp_path / ".env"
    env_file.write_text("MAX_TOOL_ROUNDS=\nKEEP_RECENT_TURNS=2\n", encoding="utf-8")
    settings = load_settings(env_file, environ={})
    assert settings.max_tool_rounds == 6
    assert settings.keep_recent_turns == 2


def test_missing_env_file_is_allowed(project_tmp_path):
    settings = load_settings(project_tmp_path / "missing.env", environ={})
    assert settings.api_key == ""
    assert settings.max_tool_rounds == 6
    assert settings.model == "deepseek-chat"


def test_env_file_does_not_modify_process_environment(project_tmp_path, monkeypatch):
    monkeypatch.delenv("MAX_TOOL_ROUNDS", raising=False)
    env_file = _write_env(project_tmp_path / ".env", max_tool_rounds="1")
    load_settings(env_file, environ={})
    import os

    assert "MAX_TOOL_ROUNDS" not in os.environ


def test_invalid_integer_error_names_the_env_variable(project_tmp_path):
    env_file = _write_env(project_tmp_path / ".env", max_tool_rounds="many")
    with pytest.raises(SettingsError, match="MAX_TOOL_ROUNDS"):
        load_settings(env_file, environ={})


def test_invalid_bool_error_names_the_env_variable(project_tmp_path):
    env_file = _write_env(project_tmp_path / ".env", run_real_model_tests="maybe")
    with pytest.raises(SettingsError, match="CHATAGENT_RUN_REAL_MODEL"):
        load_settings(env_file, environ={})


def test_invalid_ranges_are_rejected():
    with pytest.raises(SettingsError, match="MAX_TOOL_ROUNDS"):
        Settings(max_tool_rounds=0)
    with pytest.raises(SettingsError, match="CONTEXT_RESERVED_CHARS"):
        Settings(context_max_chars=500, context_reserved_chars=400)
    with pytest.raises(SettingsError, match="MODEL_TEMPERATURE"):
        Settings(temperature=3)


def test_env_example_matches_settings_defaults():
    """`.env.example` 里写出的字段与默认值必须和代码一致，避免用户照着填却对不上。"""
    example = PROJECT_ROOT / ".env.example"
    assert example.is_file()
    raw = dotenv_values(example)
    values = {key: value for key, value in raw.items() if value is not None and value != ""}
    from_example = Settings.from_mapping(values)
    defaults = Settings()
    assert from_example == defaults
    # 示例里必须包含全部字段（API Key 留空）
    for env_name in ENV_NAMES.values():
        assert env_name in raw, f".env.example 缺少 {env_name}"
    assert raw["DEEPSEEK_API_KEY"] in (None, "")
    assert Settings().system_prompt == DEFAULT_SYSTEM_PROMPT
