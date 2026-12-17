"""Tests for ``app.logging.file_logging``.

The agent runs on pydantic-ai's ``TestModel``, so no LLM is called. Log files are
written to the temporary ``log_dir`` from ``tests/conftest.py``.

Tests are grouped in one class per function under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

import json

import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from app.logging.file_logging import log_entry, log_interaction_to_file, serializer


def lookup_docs(query: str) -> list[dict]:
    """Look up documentation (a dummy tool for the test agent)."""
    return [{"section": f"result for {query}"}]


@pytest.fixture
def agent() -> Agent:
    return Agent(
        name="test_agent",
        instructions="Answer briefly.",
        tools=[lookup_docs],
        model=TestModel(),
    )


@pytest.fixture
def messages(agent):
    """The messages of one finished run: question, tool call, tool result, answer."""
    return agent.run_sync("What is mediasoup?").new_messages()


class TestLogEntry:
    def test_agent_run_returns_agent_details(self, agent, messages):
        entry = log_entry(agent, messages)

        assert entry["agent_name"] == "test_agent"
        assert entry["provider"] == "test"
        assert entry["model"] == "test"
        assert entry["tools"] == ["lookup_docs"]

    def test_agent_run_includes_system_prompt_text(self, agent, messages):
        entry = log_entry(agent, messages)

        assert "Answer briefly." in json.dumps(entry["system_prompt"], default=serializer)

    def test_agent_run_returns_all_messages_as_dicts(self, agent, messages):
        entry = log_entry(agent, messages)

        assert len(entry["messages"]) == len(messages)
        assert all(isinstance(message, dict) for message in entry["messages"])
        assert entry["messages"][0]["parts"][0]["content"] == "What is mediasoup?"


class TestLogInteractionToFile:
    def test_agent_run_writes_one_file_into_log_dir(self, agent, messages, log_dir):
        path = log_interaction_to_file(agent, messages)

        assert path.parent == log_dir
        assert list(log_dir.iterdir()) == [path]

    def test_written_file_is_valid_json_with_full_entry(self, agent, messages):
        path = log_interaction_to_file(agent, messages, source="ai-generated")

        logged = json.loads(path.read_text(encoding="utf-8"))
        assert logged["agent_name"] == "test_agent"
        assert logged["source"] == "ai-generated"
        assert logged["tools"] == ["lookup_docs"]
        assert len(logged["messages"]) == len(messages)

    def test_two_logs_in_same_second_write_two_files(self, agent, messages, log_dir):
        log_interaction_to_file(agent, messages)
        log_interaction_to_file(agent, messages)

        assert len(list(log_dir.iterdir())) == 2

    def test_custom_log_dir_writes_there_and_creates_it(self, agent, messages, tmp_path, log_dir):
        target = tmp_path / "nested" / "answers"

        path = log_interaction_to_file(agent, messages, log_dir=target)

        assert path.parent == target
        assert list(log_dir.iterdir()) == []
