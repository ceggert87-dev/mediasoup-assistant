"""Tests for ``app.data.conversation_store``.

Tests are grouped in one class per class under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from app.data.conversation_store import TITLE_LENGTH, Conversation, ConversationStore


def _agent_history(question: str, answer: str) -> list:
    """A minimal pydantic-ai history: one request and one response."""
    return [
        ModelRequest(parts=[UserPromptPart(content=question)]),
        ModelResponse(parts=[TextPart(content=answer)]),
    ]


def _conversation_with_exchange(question: str = "What is mediasoup?") -> Conversation:
    conversation = Conversation()
    conversation.add_exchange(question, "An SFU.", _agent_history(question, "An SFU."))
    return conversation


@pytest.fixture
def store(tmp_path) -> ConversationStore:
    """A store in a fresh temporary directory, deleted by pytest afterwards."""
    return ConversationStore(tmp_path / "conversations")


class TestConversation:
    def test_new_conversation_has_default_title_and_no_messages(self):
        conversation = Conversation()

        assert conversation.title == "New chat"
        assert conversation.messages == []
        assert conversation.agent_history == []

    def test_first_exchange_sets_title_to_question(self):
        conversation = _conversation_with_exchange("How do I build mediasoup?")

        assert conversation.title == "How do I build mediasoup?"

    def test_question_of_max_title_length_keeps_full_title(self):
        question = "x" * TITLE_LENGTH

        conversation = _conversation_with_exchange(question)

        assert conversation.title == question

    def test_long_first_question_truncates_title_with_ellipsis(self):
        conversation = _conversation_with_exchange("x" * (TITLE_LENGTH + 20))

        assert len(conversation.title) == TITLE_LENGTH
        assert conversation.title.endswith("…")

    def test_later_exchange_keeps_first_title(self):
        conversation = _conversation_with_exchange("First question")

        conversation.add_exchange("Second question", "Answer", [])

        assert conversation.title == "First question"

    def test_exchanges_append_user_and_assistant_messages_in_order(self):
        conversation = _conversation_with_exchange("Q1")
        conversation.add_exchange("Q2", "A2", [])

        assert [(m.role, m.content) for m in conversation.messages] == [
            ("user", "Q1"),
            ("assistant", "An SFU."),
            ("user", "Q2"),
            ("assistant", "A2"),
        ]

    def test_exchange_replaces_agent_history(self):
        conversation = _conversation_with_exchange()
        new_history = _agent_history("Q2", "A2")

        conversation.add_exchange("Q2", "A2", new_history)

        assert conversation.agent_history == new_history

    def test_exchange_updates_timestamp(self):
        long_ago = datetime(2020, 1, 1, tzinfo=UTC)
        conversation = Conversation(created_at=long_ago, updated_at=long_ago)

        conversation.add_exchange("Q", "A", [])

        assert conversation.updated_at > long_ago
        assert conversation.created_at == long_ago


class TestConversationStore:
    def test_missing_directory_is_created(self, tmp_path):
        directory = tmp_path / "nested" / "conversations"

        ConversationStore(directory)

        assert directory.is_dir()

    def test_saved_conversation_loads_with_same_content(self, store):
        conversation = _conversation_with_exchange()

        store.save(conversation)

        assert store.load(conversation.id) == conversation

    def test_saving_again_overwrites_previous_version(self, store):
        conversation = _conversation_with_exchange("Q1")
        store.save(conversation)

        conversation.add_exchange("Q2", "A2", [])
        store.save(conversation)

        assert len(store.load(conversation.id).messages) == 4
        assert len(store.list()) == 1

    def test_unknown_id_loads_none(self, store):
        assert store.load(Conversation().id) is None

    def test_path_outside_directory_is_not_read(self, store, tmp_path):
        (tmp_path / "secret.json").write_text(_conversation_with_exchange().model_dump_json())

        assert store.load("../secret") is None

    def test_invalid_id_on_save_raises_value_error(self, store):
        conversation = Conversation(id="../escape")

        with pytest.raises(ValueError, match="Invalid conversation id"):
            store.save(conversation)

    def test_empty_directory_lists_nothing(self, store):
        assert store.list() == []

    def test_several_conversations_list_most_recent_first(self, store):
        now = datetime.now(UTC)
        old, newest, middle = Conversation(), Conversation(), Conversation()
        old.updated_at = now - timedelta(days=2)
        middle.updated_at = now - timedelta(days=1)
        newest.updated_at = now
        for conversation in (old, newest, middle):
            store.save(conversation)

        assert [c.id for c in store.list()] == [newest.id, middle.id, old.id]

    def test_deleted_conversation_is_gone(self, store):
        conversation = _conversation_with_exchange()
        store.save(conversation)

        store.delete(conversation.id)

        assert store.load(conversation.id) is None
        assert store.list() == []

    def test_deleting_unknown_id_does_nothing(self, store):
        kept = _conversation_with_exchange()
        store.save(kept)

        store.delete(Conversation().id)

        assert [c.id for c in store.list()] == [kept.id]

    def test_deleting_invalid_id_keeps_files_outside_directory(self, store, tmp_path):
        outside = tmp_path / "secret.json"
        outside.write_text("{}")

        store.delete("../secret")

        assert outside.exists()
