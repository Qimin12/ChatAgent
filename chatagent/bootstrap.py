"""组装默认组件：三个内置工具 + DeepSeek 适配层 + Runtime + SessionService。"""

from __future__ import annotations

from .calculator import calculator_tool
from .config import Settings
from .context import ContextManager
from .deepseek import DeepSeekModel
from .runtime import AgentRuntime
from .search import search_tool
from .sessions import SessionService
from .storage import Storage
from .todo import todo_tool
from .tools import ToolRegistry
from .types import ModelClient
from .weather import weather_tool


def build_default_registry(storage: Storage) -> ToolRegistry:
    """注册四个内置工具。增加新工具只需在这里（或调用方）注册，不需要改 Runtime。"""
    registry = ToolRegistry()
    registry.register(calculator_tool())
    registry.register(search_tool())
    registry.register(weather_tool())
    registry.register(todo_tool(storage))
    return registry


def build_service(settings: Settings, *, model: ModelClient | None = None) -> SessionService:
    """按 Settings 组装完整服务。``model`` 可注入假模型用于离线测试。"""
    the_model: ModelClient = model if model is not None else DeepSeekModel.from_settings(settings)
    storage = Storage(settings.database_path)
    registry = build_default_registry(storage)
    context_manager = ContextManager(storage, settings, the_model)
    runtime = AgentRuntime(the_model, registry, settings)
    return SessionService(
        storage=storage,
        runtime=runtime,
        context_manager=context_manager,
        settings=settings,
    )
