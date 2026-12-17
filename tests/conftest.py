"""Shared test setup, loaded by pytest before any test."""

import pytest
from pydantic_ai import models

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
