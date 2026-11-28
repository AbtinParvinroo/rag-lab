import json
import sqlite3
import threading
import time
from pathlib import Path
from rcag.core import ComponentError, ConfigurationError

class SQLiteConversationMemory:
    """Persistent conversation history isolated by explicit session_id."""
    def __init__(self, path: str, max_messages: int = 1000):
        if max_messages < 1:
            raise ValueError("max_messages must be positive.")
        self.path = str(Path(path).expanduser())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.max_messages = max_messages
        self._lock = threading.RLock()
        self.connection = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
        try:
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created_at REAL NOT NULL)")
            self.connection.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id)")
            self.connection.commit()

        except BaseException as original_error:
            try:
                self.connection.close()
            except Exception as cleanup_error:
                if hasattr(original_error, "add_note"):
                    original_error.add_note(f"SQLite connection cleanup also failed: {type(cleanup_error).__name__}")
            finally:
                self.connection = None
            raise

    def append(self, session_id: str, role: str, content: str):
        if not session_id or not session_id.strip():
            raise ConfigurationError("session_id is required for conversation isolation.")
        if role not in {"system", "user", "assistant", "tool"} or not isinstance(content, str):
            raise ConfigurationError("Invalid conversation role or content.")
        with self._lock, self.connection:
            self.connection.execute("INSERT INTO messages(session_id, role, content, created_at) VALUES (?, ?, ?, ?)", (session_id, role, content, time.time()))
            self.connection.execute("DELETE FROM messages WHERE session_id = ? AND id NOT IN (SELECT id FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?)", (session_id, session_id, self.max_messages))

    def get(self, session_id: str, limit: int = 100):
        if not session_id or limit < 1:
            raise ConfigurationError("session_id and positive limit are required.")
        with self._lock:
            rows = self.connection.execute("SELECT role, content, created_at FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?", (session_id, min(limit, self.max_messages))).fetchall()
        return [{"role": row[0], "content": row[1], "created_at": row[2]} for row in reversed(rows)]

    def delete_session(self, session_id: str):
        with self._lock, self.connection:
            self.connection.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

    def close(self):
        with self._lock:
            self.connection.close()
