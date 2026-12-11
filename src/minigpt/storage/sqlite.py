from __future__ import annotations

import json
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
    # Answers only: how it was generated and how the user rated it.
    output_tokens: int | None = None
    duration_ms: int | None = None
    has_token_details: bool = False
    rating: int | None = None
    correction: str | None = None


# Joined to every message read, so answers carry their stats and rating.
_MESSAGE_COLUMNS = (
    "m.id, m.conversation_id, m.role, m.content, m.created_at, "
    "s.output_tokens, s.duration_ms, s.token_details IS NOT NULL AS has_token_details, "
    "r.rating, r.correction"
)
_MESSAGE_JOINS = (
    "LEFT JOIN message_stats AS s ON s.message_id = m.id "
    "LEFT JOIN message_ratings AS r ON r.message_id = m.id"
)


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
            # How each answer was generated: its tokens, time and, for the
            # confidence view, every token with its probability (JSON).
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS message_stats (
                    message_id INTEGER PRIMARY KEY,
                    output_tokens INTEGER NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    token_details TEXT,
                    FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
                )
                """
            )
            # The user's 👍 (1) or 👎 (-1) of an answer, with an optional
            # better answer; exported as fine-tuning data.
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS message_ratings (
                    message_id INTEGER PRIMARY KEY,
                    rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
                    correction TEXT CHECK (correction IS NULL OR length(trim(correction)) > 0),
                    rated_at TEXT NOT NULL,
                    FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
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
            output_tokens=row["output_tokens"],
            duration_ms=row["duration_ms"],
            has_token_details=bool(row["has_token_details"]),
            rating=row["rating"],
            correction=row["correction"],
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
            return self._insert_pair(
                connection,
                conversation_id,
                user_content,
                assistant_content,
                expected_updated_at,
            )

    def _insert_pair(
        self,
        connection: sqlite3.Connection,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        expected_updated_at: str | None,
    ) -> tuple[Message, Message]:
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
                f"SELECT {_MESSAGE_COLUMNS} FROM messages AS m {_MESSAGE_JOINS} "
                "WHERE m.conversation_id = ? ORDER BY m.id ASC",
                (conversation_id,),
            ).fetchall()
        return [self._message(row) for row in rows]

    def get_message(self, message_id: int) -> Message | None:
        with self._connection() as connection:
            row = connection.execute(
                f"SELECT {_MESSAGE_COLUMNS} FROM messages AS m {_MESSAGE_JOINS} "
                "WHERE m.id = ?",
                (message_id,),
            ).fetchone()
        return None if row is None else self._message(row)

    def replace_last_pair(
        self,
        conversation_id: str,
        replaced_ids: tuple[int, int],
        user_content: str,
        assistant_content: str,
        *,
        expected_updated_at: str | None = None,
    ) -> tuple[Message, Message]:
        """Swap the last user/assistant turn for a new one in one transaction.

        Used to answer again or to edit the last message. ``replaced_ids``
        must still be the last two messages, else nothing changes.
        """
        for content in (user_content, assistant_content):
            if not isinstance(content, str) or not content.strip():
                raise ValueError("message content cannot be empty")
        with self._connection(transaction=True) as connection:
            last = [
                row["id"]
                for row in connection.execute(
                    "SELECT id FROM messages WHERE conversation_id = ? "
                    "ORDER BY id DESC LIMIT 2",
                    (conversation_id,),
                ).fetchall()
            ][::-1]
            if last != list(replaced_ids):
                raise ConcurrentConversationUpdateError(conversation_id)
            connection.execute(
                "DELETE FROM messages WHERE id IN (?, ?)", tuple(replaced_ids)
            )
            return self._insert_pair(
                connection,
                conversation_id,
                user_content,
                assistant_content,
                expected_updated_at,
            )

    def record_message_stats(
        self,
        message_id: int,
        output_tokens: int,
        duration_ms: int,
        token_details: list | None = None,
    ) -> None:
        with self._connection(transaction=True) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO message_stats VALUES (?, ?, ?, ?)",
                (
                    message_id,
                    output_tokens,
                    duration_ms,
                    None if token_details is None
                    else json.dumps(token_details, ensure_ascii=False, separators=(",", ":")),
                ),
            )

    def get_token_details(self, message_id: int) -> list | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT token_details FROM message_stats WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        if row is None or row["token_details"] is None:
            return None
        return json.loads(row["token_details"])

    def rate_message(
        self, message_id: int, rating: int | None, correction: str | None = None
    ) -> Message | None:
        """Rate an answer (1 or -1), or remove its rating with None.

        Returns the message, or None if there is no such answer. The
        conversation's updated_at stays: a rating is not a new turn.
        """
        if rating not in (None, 1, -1):
            raise ValueError("rating must be 1, -1 or None")
        if correction is not None and not correction.strip():
            correction = None
        with self._connection(transaction=True) as connection:
            row = connection.execute(
                "SELECT role FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            if row is None or row["role"] != "assistant":
                return None
            if rating is None:
                connection.execute(
                    "DELETE FROM message_ratings WHERE message_id = ?", (message_id,)
                )
            else:
                connection.execute(
                    "INSERT OR REPLACE INTO message_ratings VALUES (?, ?, ?, ?)",
                    (
                        message_id,
                        rating,
                        None if correction is None else correction.strip(),
                        _utc_timestamp(),
                    ),
                )
        return self.get_message(message_id)

    def rated_turns(self) -> list[tuple[list[Message], Message]]:
        """Every rated answer with the messages before it, oldest first."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT m.id, m.conversation_id FROM message_ratings AS r "
                "JOIN messages AS m ON m.id = r.message_id ORDER BY m.id ASC"
            ).fetchall()
        result = []
        by_conversation: dict[str, list[Message]] = {}
        for row in rows:
            messages = by_conversation.get(row["conversation_id"])
            if messages is None:
                messages = by_conversation[row["conversation_id"]] = self.get_messages(
                    row["conversation_id"]
                )
            index = next(i for i, item in enumerate(messages) if item.id == row["id"])
            result.append((messages[:index], messages[index]))
        return result

    def get_conversation_with_messages(
        self,
        conversation_id: str,
    ) -> tuple[Conversation | None, list[Message]]:
        """Read conversation metadata and its ordered messages in one query."""
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT
                    c.id AS conversation_id,
                    c.title,
                    c.created_at AS conversation_created_at,
                    c.updated_at,
                    m.id AS message_id,
                    m.role,
                    m.content,
                    m.created_at AS message_created_at,
                    s.output_tokens,
                    s.duration_ms,
                    s.token_details IS NOT NULL AS has_token_details,
                    r.rating,
                    r.correction
                FROM conversations AS c
                LEFT JOIN messages AS m ON m.conversation_id = c.id
                {_MESSAGE_JOINS}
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
                output_tokens=row["output_tokens"],
                duration_ms=row["duration_ms"],
                has_token_details=bool(row["has_token_details"]),
                rating=row["rating"],
                correction=row["correction"],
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
