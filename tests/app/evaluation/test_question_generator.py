"""Tests for ``app.evaluation.question_generator``.

No real LLM is called: the agent's model is swapped for pydantic-ai's
``TestModel`` (fixed output) or ``FunctionModel`` (a function that sees the
request) via ``agent.override``. Real requests are blocked in ``tests/conftest.py``.

Tests are grouped in one class per class under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

import pytest
from anthropic import AsyncAnthropic
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel

from app.evaluation.question_generator import QuestionGenerator, QuestionSet

MODEL_NAME = "claude-test-model"


def _model_returning(questions: list[str]) -> TestModel:
    """A fake model whose structured output is ``questions``."""
    return TestModel(custom_output_args={"questions": questions})


def _failing_model() -> FunctionModel:
    def respond(messages, info):
        raise AssertionError("the model should not have been called")

    return FunctionModel(respond)


def _docs_must_not_be_loaded():
    raise AssertionError("docs should not have been loaded")


@pytest.fixture
def generator() -> QuestionGenerator:
    # A dummy key, so creating the client never depends on real credentials.
    return QuestionGenerator(client=AsyncAnthropic(api_key="unused"), model=MODEL_NAME)


class TestQuestionSet:
    def test_saved_set_loads_with_same_content(self, tmp_path):
        question_set = QuestionSet(questions=["Q1", "Q2"], model=MODEL_NAME)
        path = tmp_path / "questions.json"

        question_set.save(path)

        assert QuestionSet.load(path) == question_set

    def test_save_into_missing_directory_creates_it(self, tmp_path):
        path = tmp_path / "nested" / "dir" / "questions.json"

        QuestionSet(questions=["Q"], model=MODEL_NAME).save(path)

        assert path.is_file()

class TestQuestionGenerator:
    # ----- generate -----

    async def test_docs_returns_questions_from_model(self, generator):
        with generator.agent.override(model=_model_returning(["What is an SFU?", "How to build?"])):
            question_set = await generator.generate(["doc one", "doc two"])

        assert question_set.questions == ["What is an SFU?", "How to build?"]

    # ----- load_or_generate -----

    async def test_missing_file_generates_and_saves_questions(self, generator, tmp_path):
        path = tmp_path / "questions.json"

        with generator.agent.override(model=_model_returning(["Q1"])):
            question_set = await generator.load_or_generate(path, lambda: ["doc"])

        assert question_set.questions == ["Q1"]
        assert QuestionSet.load(path) == question_set

    async def test_existing_file_loads_without_calling_model_or_docs(self, generator, tmp_path):
        path = tmp_path / "questions.json"
        saved = QuestionSet(questions=["Saved question"], model="older-model")
        saved.save(path)

        with generator.agent.override(model=_failing_model()):
            question_set = await generator.load_or_generate(path, _docs_must_not_be_loaded)

        assert question_set == saved

    async def test_regenerate_replaces_existing_file(self, generator, tmp_path):
        path = tmp_path / "questions.json"
        QuestionSet(questions=["Old question"], model="older-model").save(path)

        with generator.agent.override(model=_model_returning(["New question"])):
            question_set = await generator.load_or_generate(path, lambda: ["doc"], regenerate=True)

        assert question_set.questions == ["New question"]
        assert QuestionSet.load(path).questions == ["New question"]


async def test_real_model_requests_are_blocked():
    """Guards the safety net in conftest.py: without an override, the real model is never called."""
    generator = QuestionGenerator(client=AsyncAnthropic(api_key="unused"))

    with pytest.raises(RuntimeError, match="ALLOW_MODEL_REQUESTS"):
        await generator.generate(["doc"])
