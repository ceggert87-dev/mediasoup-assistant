"""Tests for ``app.main`` (the terminal chat).

The docs and code download (and refresh) and the agent are replaced by fakes, and ``input()`` is
replaced by a list of typed lines, so the chat loop runs without network or LLM.

Test names follow ``test_<scenario>_<expected_result>``.
"""

from typing import ClassVar

import pytest

from app import main as main_module


class FakeAgent:
    """Stands in for ``MediasoupAgent``; answers by echoing the question."""

    questions: ClassVar[list[str]] = []

    def __init__(self, search, source_code=None):
        pass

    async def ask(self, prompt: str) -> str:
        FakeAgent.questions.append(prompt)
        return f"answer to {prompt}"


@pytest.fixture
def refreshes(monkeypatch) -> list[None]:
    """Records each call of ``refresh_mediasoup_docs`` instead of downloading."""
    calls: list[None] = []
    monkeypatch.setattr(main_module, "refresh_mediasoup_docs", lambda: calls.append(None))
    return calls


@pytest.fixture
def type_lines(monkeypatch, refreshes):
    """Simulate the user typing ``lines``; afterwards raise ``end`` (Ctrl-D by default)."""
    FakeAgent.questions = []
    monkeypatch.setattr(main_module, "load_mediasoup_search", lambda: "fake search")
    monkeypatch.setattr(main_module, "load_mediasoup_source_code", lambda: "fake source code")
    monkeypatch.setattr(main_module, "MediasoupAgent", FakeAgent)

    def install(*lines: str, end: type[BaseException] = EOFError):
        remaining = iter(lines)

        def fake_input(prompt=""):
            try:
                return next(remaining)
            except StopIteration:
                raise end from None

        monkeypatch.setattr("builtins.input", fake_input)

    return install


class TestMain:
    def test_questions_are_answered_until_stop(self, type_lines, capsys):
        type_lines("first?", "second?", "stop", "never asked?")

        main_module.main([])

        assert FakeAgent.questions == ["first?", "second?"]
        output = capsys.readouterr().out
        assert "answer to first?" in output
        assert "answer to second?" in output

    @pytest.mark.parametrize("command", ["quit", "  Stop  "])
    def test_exit_command_in_any_case_ends_chat(self, type_lines, command):
        type_lines(command, "never asked?")

        main_module.main([])

        assert FakeAgent.questions == []

    def test_empty_lines_are_skipped(self, type_lines):
        type_lines("", "   ", "question?", "quit")

        main_module.main([])

        assert FakeAgent.questions == ["question?"]

    def test_question_with_spaces_is_sent_trimmed(self, type_lines):
        type_lines("  question?  ", "quit")

        main_module.main([])

        assert FakeAgent.questions == ["question?"]

    @pytest.mark.parametrize("key", [EOFError, KeyboardInterrupt], ids=["ctrl_d", "ctrl_c"])
    def test_ctrl_d_or_ctrl_c_ends_chat_without_error(self, type_lines, key):
        type_lines("question?", end=key)

        main_module.main([])  # must return normally, without a traceback

        assert FakeAgent.questions == ["question?"]

    @pytest.mark.parametrize(("argv", "expected_refreshes"), [([], 0), (["--refresh-docs"], 1)])
    def test_refresh_docs_flag_controls_docs_download(self, type_lines, refreshes, argv, expected_refreshes):
        type_lines("quit")

        main_module.main(argv)

        assert len(refreshes) == expected_refreshes
