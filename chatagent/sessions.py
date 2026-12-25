"""Session 服务：会话管理、同会话串行化、Run 持久化。

Session 与 Run 是两回事：Session 是可以长期继续的对话容器，Run 是其中一次请求的执行循环。
同一个 Session 的并发提交会被排队（进程内锁），不同 Session 之间互不阻塞。
"""

from __future__ import annotations

import threading
import uuid

from .config import Settings
from .context import ContextManager
from .runtime import (
    TERMINATION_INTERNAL_ERROR,
    AgentRuntime,
    RunResult,
)
from .storage import RunRecord, Session, Storage, Todo
from .trace import Trace
from .types import Message


class SessionService:
    """对外的会话入口：发消息、查历史、查 Trace、查待办。"""

    def __init__(
        self,
        *,
        storage: Storage,
        runtime: AgentRuntime,
        context_manager: ContextManager,
        settings: Settings,
    ) -> None:
        self.storage = storage
        self.runtime = runtime
        self.context_manager = context_manager
        self.settings = settings
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ───────────────────────────── 会话 ─────────────────────────────

    def ensure_session(self, session_id: str | None = None, title: str | None = None) -> str:
        """创建会话；``session_id`` 为空时生成一个新 ID。已存在则原样返回。"""
        if session_id is None:
            session_id = f"s-{uuid.uuid4().hex[:8]}"
        self.storage.ensure_session(session_id, title=title)
        return session_id

    def get_session(self, session_id: str) -> Session | None:
        return self.storage.get_session(session_id)

    def list_sessions(self) -> list[Session]:
        return self.storage.list_sessions()

    # ───────────────────────────── 对话 ─────────────────────────────

    def send_message(self, session_id: str, user_input: str) -> RunResult:
        """在指定会话里执行一次 Run。同一会话的其他提交会在此排队等待。"""
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("用户输入不能为空")
        self.storage.ensure_session(session_id)
        lock = self._lock_for(session_id)

        with lock:
            run_id = f"run-{uuid.uuid4().hex[:12]}"
            trace = Trace()
            trace.record(
                "run_started", run_id=run_id, session_id=session_id, user_input=user_input
            )
            self.storage.start_run(run_id, session_id, user_input)
            try:
                prefix = self.context_manager.build(session_id, user_input, trace)
                result = self.runtime.run(
                    user_input,
                    context_prefix=prefix,
                    trace=trace,
                    run_id=run_id,
                    session_id=session_id,
                )
            except Exception as exc:  # 未预期错误也要落一条 Run 记录，不能留下悬空状态
                trace.record("run_failed", error=f"{type(exc).__name__}: {exc}")
                answer = "抱歉，本轮处理发生了内部错误，请稍后重试。"
                trace.record(
                    "run_finished",
                    termination_reason=TERMINATION_INTERNAL_ERROR,
                    tool_rounds_used=0,
                    answer_chars=len(answer),
                )
                result = RunResult(
                    run_id=run_id,
                    answer=answer,
                    termination_reason=TERMINATION_INTERNAL_ERROR,
                    trace=trace,
                    messages=[
                        Message(role="user", content=user_input),
                        Message(role="assistant", content=answer),
                    ],
                    session_id=session_id,
                )
            self.storage.finish_run(
                run_id,
                answer=result.answer,
                termination_reason=result.termination_reason,
                trace=result.trace,
                messages=result.messages,
            )
            return result

    # ───────────────────────────── 查询 ─────────────────────────────

    def history(self, session_id: str, limit: int | None = None) -> list[Message]:
        """会话的完整持久化历史（只含已完成 Run 的消息）。"""
        return self.storage.get_history(session_id, limit=limit)

    def runs(self, session_id: str, limit: int = 20) -> list[RunRecord]:
        return self.storage.list_runs(session_id, limit=limit)

    def get_run(self, run_id: str) -> RunRecord | None:
        return self.storage.get_run(run_id)

    def trace_for(self, run_id: str) -> Trace | None:
        run = self.storage.get_run(run_id)
        return Trace.from_json(run.trace_json) if run is not None else None

    def todos(self, session_id: str, *, include_completed: bool = True) -> list[Todo]:
        return self.storage.list_todos(session_id, include_completed=include_completed)

    def close(self) -> None:
        self.storage.close()

    # ───────────────────────────── 内部 ─────────────────────────────

    def _lock_for(self, session_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._locks.get(session_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[session_id] = lock
            return lock
