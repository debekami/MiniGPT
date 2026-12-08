import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.storage import (
    ConcurrentConversationUpdateError,
    ConversationNotFoundError,
    ConversationStore,
)


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "conversations.sqlite3"
        self.store = ConversationStore(self.database_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_create_and_read_conversation_and_messages_with_polish_text(self):
        conversation = self.store.create_conversation("  Pierwsza rozmowa  ")
        self.assertEqual(conversation.title, "Pierwsza rozmowa")
        self.assertEqual(self.store.get_conversation(conversation.id), conversation)
        self.assertEqual(self.store.get_conversation("missing"), None)

        first = self.store.add_message(conversation.id, "user", "Cześć, jak się masz?")
        second = self.store.add_message(
            conversation.id, "assistant", "Dobrze, dziękuję. A Ty?"
        )
        self.assertEqual(first.id < second.id, True)
        self.assertEqual(
            [message.content for message in self.store.get_messages(conversation.id)],
            ["Cześć, jak się masz?", "Dobrze, dziękuję. A Ty?"],
        )

        reopened_store = ConversationStore(self.database_path)
        persisted = reopened_store.get_conversation(conversation.id)
        self.assertEqual(persisted.id, conversation.id)
        self.assertEqual(persisted.title, conversation.title)
        self.assertEqual(persisted.created_at, conversation.created_at)
        self.assertEqual(persisted.updated_at, second.created_at)
        self.assertEqual(reopened_store.get_messages(conversation.id), [first, second])
        fetched, fetched_messages = reopened_store.get_conversation_with_messages(
            conversation.id
        )
        self.assertEqual(fetched, persisted)
        self.assertEqual(fetched_messages, [first, second])
        self.assertEqual(
            reopened_store.get_conversation_with_messages("missing"),
            (None, []),
        )

    def test_conversations_are_sorted_by_latest_activity(self):
        older = self.store.create_conversation("Starsza")
        newer = self.store.create_conversation("Nowsza")
        self.store.add_message(older.id, "user", "Aktywność przenosi ją na początek")

        self.assertEqual(
            [item.id for item in self.store.list_conversations()],
            [older.id, newer.id],
        )

    def test_title_can_be_changed_and_updates_activity(self):
        conversation = self.store.create_conversation("Stary tytuł")
        updated = self.store.update_title(conversation.id, "  Nowy tytuł  ")
        self.assertEqual(updated.title, "Nowy tytuł")
        self.assertGreater(updated.updated_at, conversation.updated_at)
        self.assertIsNone(self.store.update_title("missing", "tytuł"))

    def test_delete_cascades_to_messages_and_reports_missing_ids(self):
        conversation = self.store.create_conversation()
        self.store.add_message(conversation.id, "user", "Do usunięcia")

        self.assertTrue(self.store.delete_conversation(conversation.id))
        self.assertIsNone(self.store.get_conversation(conversation.id))
        self.assertEqual(self.store.get_messages(conversation.id), [])
        self.assertFalse(self.store.delete_conversation(conversation.id))

    def test_invalid_values_and_nonexistent_conversation_are_rejected(self):
        conversation = self.store.create_conversation()
        for title in ("", "   ", None):
            with self.subTest(title=title), self.assertRaises(ValueError):
                self.store.create_conversation(title)
        for role, content in (("system", "x"), ("user", "  "), ("assistant", "")):
            with self.subTest(role=role, content=content), self.assertRaises(ValueError):
                self.store.add_message(conversation.id, role, content)
        with self.assertRaises(ConversationNotFoundError):
            self.store.add_message("missing", "user", "Hello")
        with self.assertRaises(ValueError):
            self.store.update_title(conversation.id, " ")

    def test_failed_message_insert_rolls_back_activity_update(self):
        conversation = self.store.create_conversation()
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TRIGGER reject_message BEFORE INSERT ON messages
                    WHEN NEW.content = 'reject this'
                    BEGIN SELECT RAISE(ABORT, 'test rejection'); END
                    """
                )

        with self.assertRaises(sqlite3.IntegrityError):
            self.store.add_message(conversation.id, "user", "reject this")

        self.assertEqual(self.store.get_messages(conversation.id), [])
        self.assertEqual(self.store.get_conversation(conversation.id), conversation)
        # A fresh operation after the exception confirms the connection was closed.
        self.store.add_message(conversation.id, "user", "Cześć")

    def test_message_pair_is_written_atomically(self):
        conversation = self.store.create_conversation()
        user_message, assistant_message = self.store.add_message_pair(
            conversation.id, "Pytanie", "Odpowiedź"
        )
        self.assertEqual(
            [user_message, assistant_message],
            self.store.get_messages(conversation.id),
        )

    def test_message_pair_uses_compare_and_swap_for_stale_history(self):
        conversation = self.store.create_conversation()
        other_store = ConversationStore(self.database_path)
        self.store.add_message_pair(
            conversation.id,
            "Pierwsza tura",
            "Odpowiedź",
            expected_updated_at=conversation.updated_at,
        )

        with self.assertRaises(ConcurrentConversationUpdateError):
            other_store.add_message_pair(
                conversation.id,
                "Stara druga tura",
                "Nie powinna zostać zapisana",
                expected_updated_at=conversation.updated_at,
            )
        self.assertEqual(
            [message.content for message in self.store.get_messages(conversation.id)],
            ["Pierwsza tura", "Odpowiedź"],
        )

    def test_failed_pair_insert_rolls_back_both_messages_and_activity(self):
        conversation = self.store.create_conversation()
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TRIGGER reject_assistant BEFORE INSERT ON messages
                    WHEN NEW.role = 'assistant'
                    BEGIN SELECT RAISE(ABORT, 'test rejection'); END
                    """
                )

        with self.assertRaises(sqlite3.IntegrityError):
            self.store.add_message_pair(conversation.id, "Pytanie", "Odpowiedź")

        self.assertEqual(self.store.get_messages(conversation.id), [])
        self.assertEqual(self.store.get_conversation(conversation.id), conversation)

    def test_sql_values_are_bound_as_data_not_interpreted_as_sql(self):
        conversation = self.store.create_conversation("x'); DROP TABLE messages; --")
        message = self.store.add_message(
            conversation.id, "user", "'; DROP TABLE conversations; --"
        )
        self.assertEqual(self.store.get_messages(conversation.id), [message])
        self.assertEqual(len(self.store.list_conversations()), 1)


if __name__ == "__main__":
    unittest.main()
