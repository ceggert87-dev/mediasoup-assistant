"""Offline evaluation of the mediasoup agent: a step before improving it, not part of the app.

1. ``uv run eval-answers``: generate questions with an LLM, let the agent answer and log them.
2. ``uv run eval-judge``: let a second LLM grade the logged answers, results go to ``evaluations/``.
3. ``uv run eval-search``: print search results for fixed queries, judged by a human.
"""

from pathlib import Path

# Generated questions and judge results, relative to where the commands are run.
EVAL_DIR = Path("evaluations")

# The agent's logged answers to evaluation questions, kept apart from chat logs in ``logs/``.
ANSWERS_DIR = EVAL_DIR / "answers"
