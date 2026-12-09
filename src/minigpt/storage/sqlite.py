from __future__ import annotations

import os
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator


class ConversationNotFoundError(LookupError):
    """Raised when a message is added to a conversation that does not exist."""


class ConcurrentConversationUpdateError(RuntimeError):
    """Raised when a conversation changed after its history was read."""


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Message:
    id: int
    conversation_id: str
    role: str
    content: str
    created_at: str


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _timestamp_after(previous: str) -> str:
    timestamp = datetime.now(timezone.utc)
    previous_timestamp = datetime.fromisoformat(previous)
    if timestamp <= previous_timestamp:
        timestamp = previous_timestamp + timedelta(microseconds=1)
    return timestamp.isoformat(timespec="microseconds")


class ConversationStore:
    """SQLite-backed conversations with one short-lived connection per call."""

    def __init__(self, database_path: str | os.PathLike[str]):
        if not isinstance(database_path, (str, os.PathLike)):
            raise TypeError("database_path must be a path")
        path_text = os.fspath(database_path).strip()
        if not path_text or path_text == ":memory:":
            raise ValueError("database_path must be a persistent file path")
        self.database_path = Path(path_text).expanduser()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self, *, transaction: bool = False) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            if transaction:
                with connection:
                    yield connection
            else:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection(transaction=True) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id) ON DELETE CASCADE
                )
                """
            )
            # No foreign key on purpose: deleting a conversation does not give
            # back the tokens it used.
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS token_usage (
                    conversation_id TEXT PRIMARY KEY,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_conversation_id_id "
                "ON messages(conversation_id, id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_updated_at "
                "ON conversations(updated_at DESC)"
            )

    @staticmethod
    def _conversation(row: sqlite3.Row | None) -> Conversation | None:
        if row is None:
            return None
        return Conversation(
            id=row["id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _message(row: sqlite3.Row) -> Message:
        return Message(
            id=row["id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
        )

    def create_conversation(self, title: str = "Nowa rozmowa") -> Conversation:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title cannot be empty")
        conversation_id = uuid.uuid4().hex
        timestamp = _utc_timestamp()
        with self._connection(transaction=True) as connection:
            connection.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, title.strip(), timestamp, timestamp),
            )
        return Conversation(conversation_id, title.strip(), timestamp, timestamp)

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, title, created_at, updated_at "
                "FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return self._conversation(row)

    def list_conversations(self) -> list[Conversation]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, title, created_at, updated_at FROM conversations "
                "ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [self._conversation(row) for row in rows]  # type: ignore[list-item]

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
    ) -> Message:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content cannot be empty")

        timestamp = _utc_timestamp()
        with self._connection(transaction=True) as connection:
            updated = connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, conversation_id),
            )
            if updated.rowcount == 0:
                raise ConversationNotFoundError(conversation_id)
            cursor = connection.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, role, content, timestamp),
            )
            message_id = cursor.lastrowid
        return Message(message_id, conversation_id, role, content, timestamp)

    def add_message_pair(
        self,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        *,
        expected_updated_at: str | None = None,
    ) -> tuple[Message, Message]:
        """Store one complete user/assistant turn as a single transaction."""
        for content in (user_content, assistant_content):
            if not isinstance(content, str) or not content.strip():
                raise ValueError("message content cannot be empty")

        with self._connection(transaction=True) as connection:
            current = connection.execute(
                "SELECT updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if current is None:
                raise ConversationNotFoundError(conversation_id)
            previous_timestamp = current["updated_at"]
            if (
                expected_updated_at is not None
                and previous_timestamp != expected_updated_at
            ):
                raise ConcurrentConversationUpdateError(conversation_id)
            user_timestamp = _timestamp_after(previous_timestamp)
            assistant_timestamp = _timestamp_after(user_timestamp)
            updated = connection.execute(
                "UPDATE conversations SET updated_at = ? "
                "WHERE id = ? AND updated_at = ?",
                (assistant_timestamp, conversation_id, previous_timestamp),
            )
            if updated.rowcount == 0:
                raise ConcurrentConversationUpdateError(conversation_id)
            user_cursor = connection.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) "
                "VALUES (?, 'user', ?, ?)",
                (conversation_id, user_content, user_timestamp),
            )
            assistant_cursor = connection.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) "
                "VALUES (?, 'assistant', ?, ?)",
                (conversation_id, assistant_content, assistant_timestamp),
            )

        return (
            Message(
                user_cursor.lastrowid,
                conversation_id,
                "user",
                user_content,
                user_timestamp,
            ),
            Message(
                assistant_cursor.lastrowid,
                conversation_id,
                "assistant",
                assistant_content,
                assistant_timestamp,
            ),
        )

    def record_usage(
        self, conversation_id: str, input_tokens: int, output_tokens: int
    ) -> None:
        with self._connection(transaction=True) as connection:
            connection.execute(
                "INSERT INTO token_usage VALUES (?, ?, ?) "
                "ON CONFLICT (conversation_id) DO UPDATE SET "
                "input_tokens = input_tokens + excluded.input_tokens, "
                "output_tokens = output_tokens + excluded.output_tokens",
                (conversation_id, input_tokens, output_tokens),
            )

    def get_usage(self) -> dict[str, tuple[int, int]]:
        """Return (input, output) tokens by conversation, deleted ones included."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT conversation_id, input_tokens, output_tokens FROM token_usage"
            ).fetchall()
        return {
            row["conversation_id"]: (row["input_tokens"], row["output_tokens"])
            for row in rows
        }

    def get_messages(self, conversation_id: str) -> list[Message]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, conversation_id, role, content, created_at "
                "FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
        return [self._message(row) for row in rows]

    def get_conversation_with_messages(
        self,
        conversation_id: str,
    ) -> tuple[Conversation | None, list[Message]]:
        """Read conversation metadata and its ordered messages in one query."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    c.id AS conversation_id,
                    c.title,
                    c.created_at AS conversation_created_at,
                    c.updated_at,
                    m.id AS message_id,
                    m.role,
                    m.content,
                    m.created_at AS message_created_at
                FROM conversations AS c
                LEFT JOIN messages AS m ON m.conversation_id = c.id
                WHERE c.id = ?
                ORDER BY m.id ASC
                """,
                (conversation_id,),
            ).fetchall()
        if not rows:
            return None, []

        conversation = Conversation(
            id=rows[0]["conversation_id"],
            title=rows[0]["title"],
            created_at=rows[0]["conversation_created_at"],
            updated_at=rows[0]["updated_at"],
        )
        messages = [
            Message(
                id=row["message_id"],
                conversation_id=conversation_id,
                role=row["role"],
                content=row["content"],
                created_at=row["message_created_at"],
            )
            for row in rows
            if row["message_id"] is not None
        ]
        return conversation, messages

    def update_title(self, conversation_id: str, title: str) -> Conversation | None:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title cannot be empty")
        timestamp = _utc_timestamp()
        with self._connection(transaction=True) as connection:
            connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title.strip(), timestamp, conversation_id),
            )
            row = connection.execute(
                "SELECT id, title, created_at, updated_at "
                "FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return self._conversation(row)

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._connection(transaction=True) as connection:
            deleted = connection.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
        return deleted.rowcount > 0
