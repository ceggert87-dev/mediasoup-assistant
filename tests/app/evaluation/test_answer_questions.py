"""Tests for ``app.evaluation.answer_questions``.

Only ``clear_answers`` is tested, because it deletes files. Answers are written to
the temporary ``answers_dir`` from ``tests/conftest.py``.

Test names follow ``test_<scenario>_<expected_result>``.
"""

import json
from pathlib import Path

import pytest

from app.evaluation.answer_questions import clear_answers
from app.mediasoup_agent import AGENT_NAME


def _write_log(directory: Path, name: str, source: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps({"source": source, "messages": []}), encoding="utf-8")
    return path


@pytest.fixture
def logs(answers_dir, log_dir) -> dict[str, Path]:
    return {
        "generated": _write_log(answers_dir, f"{AGENT_NAME}_1.json", "ai-generated"),
        "manual": _write_log(answers_dir, f"{AGENT_NAME}_2.json", "manual"),
        "other_agent": _write_log(answers_dir, "other_agent_4.json", "ai-generated"),
        # A chat log in logs/ whose source would match: it lives elsewhere and must survive.
        "chat": _write_log(log_dir, f"{AGENT_NAME}_3.json", "ai-generated"),
    }


class TestClearAnswers:
    def test_confirmed_deletes_only_this_agents_answers_for_source(self, logs, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda prompt: "y")

        deleted = clear_answers("ai-generated")

        assert deleted == 1
        assert not logs["generated"].exists()
        assert all(logs[name].exists() for name in ["manual", "chat", "other_agent"])

    def test_declined_deletes_nothing(self, logs, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda prompt: "n")

        assert clear_answers("ai-generated") == 0
        assert all(path.exists() for path in logs.values())

    def test_assume_yes_deletes_without_asking(self, logs, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("should not ask"))

        assert clear_answers("manual", assume_yes=True) == 1
        assert not logs["manual"].exists()
