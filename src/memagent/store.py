"""SQLite persistence. One table, JSON rows, indexed by user."""

from __future__ import annotations

import json
import sqlite3
import threading

from .models import MemoryItem


class SQLiteStore:
    def __init__(self, path: str = ":memory:") -> None:
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, "
                "kind TEXT NOT NULL, created_at REAL NOT NULL, row TEXT NOT NULL)"
            )
            self._db.execute("CREATE INDEX IF NOT EXISTS ix_user ON memories(user_id, kind)")
            self._db.commit()

    def put(self, item: MemoryItem) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?, ?)",
                (item.id, item.user_id, item.kind, item.created_at, json.dumps(item.to_row())),
            )
            self._db.commit()

    def get(self, item_id: str) -> MemoryItem | None:
        with self._lock:
            row = self._db.execute("SELECT row FROM memories WHERE id = ?", (item_id,)).fetchone()
        return MemoryItem.from_row(json.loads(row[0])) if row else None

    def list(self, user_id: str, kind: str | None = None) -> list[MemoryItem]:
        q, args = "SELECT row FROM memories WHERE user_id = ?", [user_id]
        if kind:
            q += " AND kind = ?"
            args.append(kind)
        with self._lock:
            rows = self._db.execute(q + " ORDER BY created_at", args).fetchall()
        return [MemoryItem.from_row(json.loads(r[0])) for r in rows]

    def delete(self, item_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM memories WHERE id = ?", (item_id,))
            self._db.commit()

    def users(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._db.execute("SELECT DISTINCT user_id FROM memories")]
