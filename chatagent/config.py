"""应用配置：全部来自 `.env`（由 python-dotenv 读取）与系统环境变量。

- 不手写 env 文件解析器；统一使用 ``python-dotenv`` 的 ``dotenv_values``。
- 同名系统环境变量优先于 `.env` 文件里的值，方便部署时覆盖。
- 缺少的可选项使用下面的默认值；配置非法时立刻抛出 ``SettingsError``，并指出环境变量名。
- 本模块不会打印任何配置值，API Key 只保存在 ``Settings`` 里交给模型适配层。
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from .errors import SettingsError

DEFAULT_SYSTEM_PROMPT = (
    "你是一个简洁、可靠的助手。需要计算时调用 calculator；"
    "需要查找固定资料时调用 search（mock 搜索，不是联网、不是实时信息）；"
    "天气只能使用 weather 的 mock 数据并说明是模拟数据；"
    "待办使用 todo 工具（按当前会话隔离）。看到工具结果后再给出最终答复。"
)

# Settings 字段名 -> .env 中使用的环境变量名。只有这张表负责命名映射。
ENV_NAMES: dict[str, str] = {
    "api_key": "DEEPSEEK_API_KEY",
    "base_url": "DEEPSEEK_BASE_URL",
    "model": "DEEPSEEK_MODEL",
    "temperature": "MODEL_TEMPERATURE",
    "max_output_tokens": "MODEL_MAX_OUTPUT_TOKENS",
    "model_timeout_seconds": "MODEL_TIMEOUT_SECONDS",
    "model_max_retries": "MODEL_MAX_RETRIES",
    "model_retry_backoff_seconds": "MODEL_RETRY_BACKOFF_SECONDS",
    "max_tool_rounds": "MAX_TOOL_ROUNDS",
    "keep_recent_turns": "KEEP_RECENT_TURNS",
    "context_max_chars": "CONTEXT_MAX_CHARS",
    "context_reserved_chars": "CONTEXT_RESERVED_CHARS",
    "summary_max_chars": "SUMMARY_MAX_CHARS",
    "summary_input_max_chars": "SUMMARY_INPUT_MAX_CHARS",
    "system_prompt": "SYSTEM_PROMPT",
    "tool_timeout_seconds": "TOOL_TIMEOUT_SECONDS",
    "tool_output_max_chars": "TOOL_OUTPUT_MAX_CHARS",
    "database_path": "DATABASE_PATH",
    "run_real_model_tests": "CHATAGENT_RUN_REAL_MODEL",
}


@dataclass(frozen=True)
class Settings:
    """一次进程使用的完整配置。字段默认值与 `.env.example` 保持一致。"""

    # ── 模型（DeepSeek / OpenAI 兼容接口） ──
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    temperature: float = 0.0
    max_output_tokens: int = 1024
    model_timeout_seconds: float = 60.0
    model_max_retries: int = 2
    model_retry_backoff_seconds: float = 1.0

    # ── Agent 循环 ──
    max_tool_rounds: int = 6

    # ── 上下文与摘要 ──
    # 消息字符数只是 token 的近似（中文约 1 字符 ≈ 1 token，英文更省），因此偏保守。
    context_max_chars: int = 24000
    context_reserved_chars: int = 8000
    keep_recent_turns: int = 4
    summary_max_chars: int = 2000
    summary_input_max_chars: int = 12000

    # ── 工具 ──
    tool_timeout_seconds: float = 5.0
    tool_output_max_chars: int = 2000

    # ── 存储 ──
    database_path: str = "data/chatagent.db"

    # ── 提示词 ──
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    # ── 可选：真实模型端到端测试开关（会计费，默认关闭） ──
    run_real_model_tests: bool = False

    def __post_init__(self) -> None:
        self._require(self.max_tool_rounds >= 1, "max_tool_rounds", "必须 >= 1")
        self._require(self.keep_recent_turns >= 0, "keep_recent_turns", "必须 >= 0")
        self._require(self.model_max_retries >= 0, "model_max_retries", "必须 >= 0")
        self._require(self.model_timeout_seconds > 0, "model_timeout_seconds", "必须 > 0")
        self._require(
            self.model_retry_backoff_seconds >= 0, "model_retry_backoff_seconds", "必须 >= 0"
        )
        self._require(self.max_output_tokens >= 1, "max_output_tokens", "必须 >= 1")
        self._require(0 <= self.temperature <= 2, "temperature", "必须在 0 到 2 之间")
        self._require(self.context_max_chars >= 300, "context_max_chars", "必须 >= 300")
        self._require(self.context_reserved_chars >= 0, "context_reserved_chars", "必须 >= 0")
        self._require(
            self.context_prompt_budget_chars >= 200,
            "context_reserved_chars",
            "不能太大：CONTEXT_MAX_CHARS - CONTEXT_RESERVED_CHARS 必须 >= 200",
        )
        self._require(self.summary_max_chars >= 50, "summary_max_chars", "必须 >= 50")
        self._require(self.summary_input_max_chars >= 100, "summary_input_max_chars", "必须 >= 100")
        self._require(self.tool_timeout_seconds > 0, "tool_timeout_seconds", "必须 > 0")
        self._require(self.tool_output_max_chars >= 80, "tool_output_max_chars", "必须 >= 80")
        self._require(bool(self.database_path.strip()), "database_path", "不能为空")
        self._require(bool(self.system_prompt.strip()), "system_prompt", "不能为空")
        self._require(bool(self.model.strip()), "model", "不能为空")
        self._require(bool(self.base_url.strip()), "base_url", "不能为空")

    @property
    def context_prompt_budget_chars(self) -> int:
        """构建历史上下文时可用的字符预算（硬上限减去给输出/工具结果预留的空间）。"""
        return self.context_max_chars - self.context_reserved_chars

    def _require(self, condition: bool, field_name: str, message: str) -> None:
        if not condition:
            env_name = ENV_NAMES.get(field_name, field_name)
            raise SettingsError(f"配置项 {env_name} {message}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "Settings":
        """从「环境变量名 -> 值」的映射构造 Settings。值统一按字符串解析。"""
        kwargs: dict[str, Any] = {}
        for field in fields(cls):
            env_name = ENV_NAMES[field.name]
            raw = mapping.get(env_name)
            if raw is None:
                continue
            text = str(raw).strip()
            if not text:
                continue  # 空值等同于未配置，使用默认值
            kwargs[field.name] = _convert(field.name, env_name, text, field.type)
        return cls(**kwargs)


def _convert(field_name: str, env_name: str, text: str, annotation: Any) -> Any:
    """按字段类型解析字符串；出错时给出可操作的错误信息（不回显敏感值）。"""
    try:
        if annotation is int:
            return int(text)
        if annotation is float:
            return float(text)
        if annotation is bool:
            return _parse_bool(text)
        return text
    except ValueError as exc:
        expected = {int: "整数", float: "数字", bool: "布尔值 (true/false 或 1/0)"}.get(
            annotation, "文本"
        )
        raise SettingsError(f"配置项 {env_name} 必须是{expected}，当前值无法解析") from exc


def _parse_bool(text: str) -> bool:
    normalized = text.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"无法解析为布尔值: {text!r}")


def load_settings(
    env_file: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """读取 `.env`（默认当前目录下的 `.env`）并用 python-dotenv 解析。

    ``environ`` 用于测试或调用方显式传入环境变量；为 None 时读取 ``os.environ``。
    环境变量优先于 `.env` 文件。文件不存在时仍可只靠环境变量与默认值运行。
    """
    path = Path(env_file) if env_file is not None else Path(".env")
    file_values: dict[str, Any] = {}
    if path.is_file():
        # dotenv_values 只解析文件，不修改全局 os.environ；值可能为 None（无等号的行）。
        file_values = {key: value for key, value in dotenv_values(path).items() if value is not None}

    environment = os.environ if environ is None else environ
    merged: dict[str, Any] = {**file_values, **environment}
    return Settings.from_mapping(merged)
