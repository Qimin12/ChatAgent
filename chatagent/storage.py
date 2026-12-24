"""SQLite 持久化：会话、Run、消息、待办、摘要指针与 Trace。

这里保存的是「完整历史」；模型每次看到什么由 context.py 决定。
"""

from __future__ import annotations

import itertools
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .errors import StorageError
from .trace import Trace
from .types import Message, ToolCall

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id                  TEXT PRIMARY KEY,
    session_id          TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    user_input          TEXT NOT NULL,
    answer              TEXT NOT NULL DEFAULT '',
    termination_reason  TEXT NOT NULL DEFAULT '',
    status              TEXT NOT NULL DEFAULT 'running',
    created_at          TEXT NOT NULL,
    finished_at         TEXT,
    trace_json          TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id, created_at);

CREATE TABLE IF NOT EXISTS messages (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    run_id           TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    position         INTEGER NOT NULL,
    role             TEXT NOT NULL,
    content          TEXT NOT NULL DEFAULT '',
    tool_calls_json  TEXT NOT NULL DEFAULT '[]',
    tool_call_id     TEXT,
    name             TEXT,
    created_at       TEXT NOT NULL,
    UNIQUE(run_id, position)
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS todos (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    title       TEXT NOT NULL,
    due         TEXT,
    done        INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_todos_session ON todos(session_id, done, id);

CREATE TABLE IF NOT EXISTS summaries (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    summary             TEXT NOT NULL,
    through_message_id  INTEGER NOT NULL,
    through_run_id      TEXT,
    ok                  INTEGER NOT NULL DEFAULT 1,
    error               TEXT,
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_summaries_session ON summaries(session_id, id);
"""

_UNSET = object()


def utc_now() -> str:
    """统一使用带时区的 UTC ISO 时间字符串。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Session:
    id: str
    title: str
    created_at: str
    updated_at: str
    run_count: int = 0


@dataclass(frozen=True)
class RunRecord:
    id: str
    session_id: str
    user_input: str
    answer: str
    termination_reason: str
    status: str
    created_at: str
    finished_at: str | None
    trace_json: str


@dataclass(frozen=True)
class HistoryTurn:
    """一个已完成的轮次：一次 Run 产生的全部消息（用户输入、工具调用/结果、最终答复）。"""

    run_id: str
    messages: tuple[Message, ...]
    first_message_id: int
    last_message_id: int


@dataclass(frozen=True)
class SummaryRecord:
    id: int
    session_id: str
    summary: str
    through_message_id: int
    through_run_id: str | None
    ok: bool
    error: str | None
    created_at: str


@dataclass(frozen=True)
class Todo:
    id: int
    session_id: str
    title: str
    due: str | None
    done: bool
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        """给模型/CLI 看的字段；无需暴露 session_id（它已由 Runtime 绑定）。"""
        return {
            "id": self.id,
            "title": self.title,
            "due": self.due,
            "done": self.done,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class Storage:
    """SQLite 存储。单连接 + 可重入锁，支持 :memory:（测试）与普通文件数据库。"""

    def __init__(self, path: str | Path = "data/chatagent.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            parent = Path(self.path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ───────────────────────────── 会话 ─────────────────────────────

    def ensure_session(self, session_id: str, title: str | None = None) -> Session:
        now = utc_now()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is not None:
                return _row_to_session(row)
            self._conn.execute(
                "INSERT INTO sessions(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, title or f"会话 {session_id}", now, now),
            )
        return Session(
            id=session_id, title=title or f"会话 {session_id}", created_at=now, updated_at=now
        )

    def get_session(self, session_id: str) -> Session | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        return _row_to_session(row) if row is not None else None

    def list_sessions(self) -> list[Session]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       (SELECT COUNT(*) FROM runs r WHERE r.session_id = s.id) AS run_count
                FROM sessions s
                ORDER BY s.updated_at DESC, s.created_at DESC
                """
            ).fetchall()
        return [_row_to_session(row) for row in rows]

    # ───────────────────────────── Runs ─────────────────────────────

    def start_run(self, run_id: str, session_id: str, user_input: str) -> None:
        now = utc_now()
        try:
            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT INTO runs(id, session_id, user_input, status, created_at) "
                    "VALUES (?, ?, ?, 'running', ?)",
                    (run_id, session_id, user_input, now),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(f"无法创建 Run：会话 {session_id!r} 不存在或 Run ID 重复") from exc

    def finish_run(
        self,
        run_id: str,
        *,
        answer: str,
        termination_reason: str,
        trace: Trace | str,
        messages: Sequence[Message],
    ) -> None:
        """原子地写入终止信息、Trace 与本轮新产生的全部消息。"""
        now = utc_now()
        trace_json = trace.to_json() if isinstance(trace, Trace) else trace
        try:
            with self._lock, self._conn:
                row = self._conn.execute(
                    "SELECT session_id FROM runs WHERE id = ?", (run_id,)
                ).fetchone()
                if row is None:
                    raise StorageError(f"Run 不存在: {run_id}")
                session_id = row["session_id"]
                self._conn.execute(
                    "UPDATE runs SET answer = ?, termination_reason = ?, status = 'finished', "
                    "finished_at = ?, trace_json = ? WHERE id = ?",
                    (answer, termination_reason, now, trace_json, run_id),
                )
                self._conn.executemany(
                    "INSERT INTO messages(session_id, run_id, position, role, content, "
                    "tool_calls_json, tool_call_id, name, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            session_id,
                            run_id,
                            position,
                            message.role,
                            message.content,
                            _dump_tool_calls(message.tool_calls),
                            message.tool_call_id,
                            message.name,
                            now,
                        )
                        for position, message in enumerate(messages)
                    ],
                )
                self._conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
                )
        except sqlite3.Error as exc:
            raise StorageError(f"保存 Run 失败: {exc}") from exc

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_run(row) if row is not None else None

    def list_runs(self, session_id: str, limit: int = 20) -> list[RunRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE session_id = ? ORDER BY created_at DESC, rowid DESC "
                "LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [_row_to_run(row) for row in rows]

    # ───────────────────────────── 消息与轮次 ─────────────────────────────

    def get_history(self, session_id: str, limit: int | None = None) -> list[Message]:
        """返回会话完整历史（只含已完成 Run 的消息）。limit 取最后 N 条。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.* FROM messages m
                JOIN runs r ON r.id = m.run_id
                WHERE m.session_id = ? AND r.status = 'finished'
                ORDER BY m.id
                """,
                (session_id,),
            ).fetchall()
        messages = [_row_to_message(row) for row in rows]
        if limit is not None and limit >= 0:
            messages = messages[-limit:] if limit else []
        return messages

    def unsummarized_turns(self, session_id: str, after_message_id: int = 0) -> list[HistoryTurn]:
        """返回摘要指针之后、已完成的完整轮次（按 Run 分组，组内按消息顺序）。

        只有 ``status='finished'`` 的 Run 才会出现，因此不会拿到半截的轮次；
        摘要切口只可能落在两个 HistoryTurn 之间。
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.* FROM messages m
                JOIN runs r ON r.id = m.run_id
                WHERE m.session_id = ? AND r.status = 'finished' AND m.id > ?
                ORDER BY m.id
                """,
                (session_id, after_message_id),
            ).fetchall()

        turns: list[HistoryTurn] = []
        for run_id, group in itertools.groupby(rows, key=lambda row: row["run_id"]):
            group_rows = list(group)
            turns.append(
                HistoryTurn(
                    run_id=run_id,
                    messages=tuple(_row_to_message(row) for row in group_rows),
                    first_message_id=group_rows[0]["id"],
                    last_message_id=group_rows[-1]["id"],
                )
            )
        return turns

    # ───────────────────────────── 摘要 ─────────────────────────────

    def latest_summary(self, session_id: str) -> SummaryRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM summaries WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        return _row_to_summary(row) if row is not None else None

    def save_summary(
        self,
        session_id: str,
        summary: str,
        through_message_id: int,
        through_run_id: str | None,
        *,
        ok: bool = True,
        error: str | None = None,
    ) -> SummaryRecord:
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO summaries(session_id, summary, through_message_id, through_run_id, "
                "ok, error, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, summary, through_message_id, through_run_id, int(ok), error, now),
            )
            summary_id = int(cursor.lastrowid)
        return SummaryRecord(
            id=summary_id,
            session_id=session_id,
            summary=summary,
            through_message_id=through_message_id,
            through_run_id=through_run_id,
            ok=ok,
            error=error,
            created_at=now,
        )

    # ───────────────────────────── 待办（按 Session 隔离） ─────────────────────────────

    def add_todo(self, session_id: str, title: str, due: str | None = None) -> Todo:
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO todos(session_id, title, due, done, created_at, updated_at) "
                "VALUES (?, ?, ?, 0, ?, ?)",
                (session_id, title, due, now, now),
            )
            todo_id = int(cursor.lastrowid)
        return Todo(todo_id, session_id, title, due, False, now, now)

    def get_todo(self, session_id: str, todo_id: int) -> Todo | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM todos WHERE session_id = ? AND id = ?", (session_id, todo_id)
            ).fetchone()
        return _row_to_todo(row) if row is not None else None

    def list_todos(
        self, session_id: str, *, include_completed: bool = True
    ) -> list[Todo]:
        sql = "SELECT * FROM todos WHERE session_id = ?"
        params: list[Any] = [session_id]
        if not include_completed:
            sql += " AND done = 0"
        sql += " ORDER BY done ASC, id ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_todo(row) for row in rows]

    def update_todo(
        self,
        session_id: str,
        todo_id: int,
        *,
        title: str | None = None,
        due: str | None | object = _UNSET,
    ) -> Todo | None:
        """更新标题和/或截止时间；due=None 表示清空截止时间，不传 due 表示不改。"""
        current = self.get_todo(session_id, todo_id)
        if current is None:
            return None
        new_title = current.title if title is None else title
        new_due = current.due if due is _UNSET else due
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE todos SET title = ?, due = ?, updated_at = ? "
                "WHERE session_id = ? AND id = ?",
                (new_title, new_due, now, session_id, todo_id),
            )
        return Todo(
            id=current.id,
            session_id=current.session_id,
            title=new_title,
            due=new_due,  # type: ignore[arg-type]
            done=current.done,
            created_at=current.created_at,
            updated_at=now,
        )

    def set_todo_done(self, session_id: str, todo_id: int, done: bool) -> Todo | None:
        current = self.get_todo(session_id, todo_id)
        if current is None:
            return None
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE todos SET done = ?, updated_at = ? WHERE session_id = ? AND id = ?",
                (int(done), now, session_id, todo_id),
            )
        return Todo(
            id=current.id,
            session_id=current.session_id,
            title=current.title,
            due=current.due,
            done=done,
            created_at=current.created_at,
            updated_at=now,
        )

    def delete_todo(self, session_id: str, todo_id: int) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM todos WHERE session_id = ? AND id = ?", (session_id, todo_id)
            )
        return cursor.rowcount > 0


# ───────────────────────────── 行转换辅助 ─────────────────────────────


def _row_to_session(row: sqlite3.Row) -> Session:
    return Session(
        id=row["id"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        run_count=int(row["run_count"]) if "run_count" in row.keys() else 0,
    )


def _row_to_run(row: sqlite3.Row) -> RunRecord:
    return RunRecord(
        id=row["id"],
        session_id=row["session_id"],
        user_input=row["user_input"],
        answer=row["answer"],
        termination_reason=row["termination_reason"],
        status=row["status"],
        created_at=row["created_at"],
        finished_at=row["finished_at"],
        trace_json=row["trace_json"],
    )


def _row_to_summary(row: sqlite3.Row) -> SummaryRecord:
    return SummaryRecord(
        id=row["id"],
        session_id=row["session_id"],
        summary=row["summary"],
        through_message_id=row["through_message_id"],
        through_run_id=row["through_run_id"],
        ok=bool(row["ok"]),
        error=row["error"],
        created_at=row["created_at"],
    )


def _row_to_todo(row: sqlite3.Row) -> Todo:
    return Todo(
        id=row["id"],
        session_id=row["session_id"],
        title=row["title"],
        due=row["due"],
        done=bool(row["done"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_message(row: sqlite3.Row) -> Message:
    raw_calls = json.loads(row["tool_calls_json"] or "[]")
    tool_calls = tuple(
        ToolCall(id=item["id"], name=item["name"], arguments=item.get("arguments"))
        for item in raw_calls
    )
    return Message(
        role=row["role"],
        content=row["content"],
        tool_calls=tool_calls,
        tool_call_id=row["tool_call_id"],
        name=row["name"],
    )


def _dump_tool_calls(tool_calls: Sequence[ToolCall]) -> str:
    return json.dumps(
        [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in tool_calls
        ],
        ensure_ascii=False,
    )
