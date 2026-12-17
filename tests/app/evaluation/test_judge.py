"""Tests for ``app.evaluation.judge``.

Only the judge's own logic is tested: reading logs, shrinking them for the prompt,
and turning results into rows. No LLM is called.

Tests are grouped in one class per function under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

import json
from pathlib import Path

import pytest

from app.evaluation.judge import (
    EvaluationCheck,
    EvaluationChecklist,
    build_user_prompt,
    instructions_text,
    load_eval_set,
    simplify_log_messages,
    to_rows,
)

MESSAGES = [
    {"kind": "request", "parts": [{"part_kind": "user-prompt", "content": "Is NACK supported?", "timestamp": "t"}]},
    {
        "kind": "response",
        "parts": [
            {"part_kind": "thinking", "content": "Let me search.", "signature": "x" * 500},
            {"part_kind": "tool-call", "tool_name": "search", "args": {"query": "nack"}, "tool_call_id": "c1"},
        ],
    },
    {
        "kind": "request",
        "parts": [
            {"part_kind": "tool-return", "content": [{"section": "long docs"}], "tool_call_id": "c1", "timestamp": "t"}
        ],
    },
    {"kind": "response", "parts": [{"part_kind": "text", "content": "Yes, it is.", "id": "m1"}]},
]


def _log_record(source="ai-generated", system_prompt="Be helpful.") -> dict:
    return {"system_prompt": system_prompt, "source": source, "messages": MESSAGES}


def _write_log(log_dir: Path, name: str, **record) -> None:
    (log_dir / name).write_text(json.dumps(_log_record(**record)), encoding="utf-8")


class TestLoadEvalSet:
    def test_logs_of_other_agents_and_sources_are_skipped(self, tmp_path):
        _write_log(tmp_path, "agent_v8_1.json")
        _write_log(tmp_path, "agent_v8_2.json", source="manual")
        _write_log(tmp_path, "other_agent_3.json")

        eval_set = load_eval_set(tmp_path, agent_name="agent_v8", source="ai-generated")

        assert [record["log_file"].name for record in eval_set] == ["agent_v8_1.json"]


class TestInstructionsText:
    def test_plain_string_returns_it(self):
        assert instructions_text("Be helpful.") == "Be helpful."

    def test_pydantic_ai_instruction_list_returns_its_text(self):
        system_prompt = [{"instruction": "Be helpful.", "source": {"kind": "agent"}}]

        assert instructions_text(system_prompt) == "Be helpful."


class TestSimplifyLogMessages:
    def test_search_results_are_redacted(self):
        simplified = simplify_log_messages(MESSAGES)

        assert simplified[2]["parts"][0]["content"] == "RETURN_RESULTS_REDACTED"

    def test_ids_timestamps_and_signatures_are_removed_but_content_kept(self):
        simplified = json.dumps(simplify_log_messages(MESSAGES))

        for removed in ['"timestamp"', '"tool_call_id"', '"id"', '"signature"']:
            assert removed not in simplified
        for kept in ["Is NACK supported?", "Let me search.", "nack", "Yes, it is."]:
            assert kept in simplified

    def test_original_messages_are_not_changed(self):
        before = json.dumps(MESSAGES)

        simplify_log_messages(MESSAGES)

        assert json.dumps(MESSAGES) == before


class TestBuildUserPrompt:
    def test_log_record_fills_instructions_question_answer_and_log(self):
        prompt = build_user_prompt(_log_record())

        assert "<INSTRUCTIONS>Be helpful.</INSTRUCTIONS>" in prompt
        assert "<QUESTION>Is NACK supported?</QUESTION>" in prompt
        assert "<ANSWER>Yes, it is.</ANSWER>" in prompt
        assert "RETURN_RESULTS_REDACTED" in prompt


class TestToRows:
    def test_result_returns_one_row_with_each_check_and_justification(self):
        record = {**_log_record(), "log_file": Path("logs/agent_v8_1.json")}
        result = EvaluationChecklist(
            checklist=[EvaluationCheck(check_name="answer_relevant", justification="On topic.", check_pass=True)],
            summary="Good.",
            total_score=0.9,
        )

        [row] = to_rows([(record, result)])

        assert row == {
            "file": "agent_v8_1.json",
            "question": "Is NACK supported?",
            "answer": "Yes, it is.",
            "total_score": pytest.approx(0.9),
            "answer_relevant": True,
            "answer_relevant_justification": "On topic.",
        }
