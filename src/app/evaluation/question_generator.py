"""Generate realistic test questions from documentation and persist them.

Typical use:

    generator = QuestionGenerator()
    question_set = await generator.load_or_generate(
        Path("evaluations/questions.json"),
        lambda: [doc["content"] for doc in docs],
    )
    for question in question_set.questions:
        ...

The first run calls the model and writes ``questions.json``; later runs load
the file, so the same questions can be reused across evaluations.
"""

import json
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path

from anthropic import AsyncAnthropic
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

DEFAULT_MODEL = "claude-haiku-5-5"

DEFAULT_PROMPT = """
You are helping to create test questions for an AI agent that answers questions about mediasoup, a WebRTC-based
SFU library for video conferencing with multiple users.

Based on the provided documentation, generate realistic questions that developers might ask.

The questions should:

- Be natural and varied in style
- Range from simple to complex
- Include both specific technical questions and general information about the library.

Generate one question for each record if there is enough content,
and possibly 2-3 additional questions if the document has lots of content.
""".strip()


class QuestionsList(BaseModel):
    """Structured output the model must return."""

    questions: list[str]


class QuestionSet(BaseModel):
    """A generated set of questions plus how it was produced, for persisting."""

    questions: list[str]
    model: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def save(self, path: Path) -> None:
        """Write the set to ``path`` as JSON, creating parent directories."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "QuestionSet":
        """Read a set previously written with :meth:`save`."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class QuestionGenerator:
    """Generate test questions from documentation texts with a pydantic-ai agent.

    Args:
        client: Anthropic client to use. Defaults to a new ``AsyncAnthropic()``.
        model: Model name. Defaults to ``DEFAULT_MODEL``.
        instructions: Agent instructions. Defaults to ``DEFAULT_PROMPT``.
    """

    def __init__(
        self,
        client: AsyncAnthropic | None = None,
        model: str = DEFAULT_MODEL,
        instructions: str = DEFAULT_PROMPT,
    ):
        client = client or AsyncAnthropic()
        self.model = model
        question_model = AnthropicModel(model, provider=AnthropicProvider(anthropic_client=client))
        self.agent = Agent(
            name="question_generator",
            instructions=instructions,
            model=question_model,
            output_type=QuestionsList,
        )

    async def generate(self, docs: Iterable[str]) -> QuestionSet:
        """Generate questions for ``docs`` (one text per record)."""
        prompt = json.dumps(list(docs))
        result = await self.agent.run(prompt)
        return QuestionSet(questions=result.output.questions, model=self.model)

    async def load_or_generate(
        self,
        path: Path,
        docs: Callable[[], Iterable[str]],
        regenerate: bool = False,
    ) -> QuestionSet:
        """Load questions from ``path``, generating and saving them if needed.

        Args:
            path: JSON file to read from / write to.
            docs: Called only when generating, so the (slow) doc download
                is skipped when the file already exists.
            regenerate: Ignore an existing file and generate a fresh set.
        """
        if path.exists() and not regenerate:
            return QuestionSet.load(path)

        question_set = await self.generate(docs())
        question_set.save(path)
        return question_set
