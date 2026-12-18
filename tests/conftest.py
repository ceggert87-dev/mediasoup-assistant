"""Shared test setup, loaded by pytest before any test."""

import pytest
from pydantic_ai import models

from app import evaluation
from app.data import cache
from app.logging import file_logging

# Safety net: any real LLM request in a test fails instead of calling (and paying for)
# the Claude API. Tests use pydantic-ai's TestModel / FunctionModel instead.
models.ALLOW_MODEL_REQUESTS = False


@pytest.fixture(autouse=True)
def log_dir(tmp_path, monkeypatch):
    """Safety net: interaction logs go to a temporary folder, never into the real ``logs/``."""
    directory = tmp_path / "logs"
    directory.mkdir()
    monkeypatch.setattr(file_logging, "LOG_DIR", directory)
    return directory


@pytest.fixture(autouse=True)
def answers_dir(tmp_path, monkeypatch):
    """Safety net: evaluation answers go to a temporary folder, never into the real ``evaluations/answers/``."""
    directory = tmp_path / "eval_answers"
    monkeypatch.setattr(evaluation, "ANSWERS_DIR", directory)
    return directory


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    """Safety net: cached docs and embeddings go to a temporary folder, never into the real ``.cache/``."""
    directory = tmp_path / "cache"
    monkeypatch.setattr(cache, "CACHE_DIR", directory)
    return directory
