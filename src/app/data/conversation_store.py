"""Persist chat conversations as JSON files, one file per conversation.

Each conversation keeps two views of the same exchange:

* ``messages``: what the user saw (question / answer text), for displaying.
* ``agent_history``: pydantic-ai's full message list, including tool calls and
  search results, passed back to the agent so follow-up questions have context.
"""

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai.messages import ModelMessage

TITLE_LENGTH = 60
_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Conversation(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    title: str = "New chat"
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
    messages: list[ChatMessage] = Field(default_factory=list)
    agent_history: list[ModelMessage] = Field(default_factory=list)

    def add_exchange(self, question: str, answer: str, agent_history: list[ModelMessage]) -> None:
        """Record one question/answer turn and the agent's updated history."""
        if not self.messages:
            self.title = question if len(question) <= TITLE_LENGTH else question[: TITLE_LENGTH - 1] + "…"
        self.messages.append(ChatMessage(role="user", content=question))
        self.messages.append(ChatMessage(role="assistant", content=answer))
        self.agent_history = agent_history
        self.updated_at = _now()


class ConversationStore:
    """Read and write conversations in ``directory`` (created if missing)."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, conversation_id: str) -> Path | None:
        # Only accept our own IDs, so an ID from e.g. a URL can't point outside the folder.
        if not _ID_PATTERN.match(conversation_id):
            return None
        return self.directory / f"{conversation_id}.json"

    def save(self, conversation: Conversation) -> None:
        path = self._path(conversation.id)
        if path is None:
            raise ValueError(f"Invalid conversation id: {conversation.id!r}")
        path.write_text(conversation.model_dump_json(indent=2), encoding="utf-8")

    def load(self, conversation_id: str) -> Conversation | None:
        """Return the conversation, or ``None`` if it doesn't exist."""
        path = self._path(conversation_id)
        if path is None or not path.exists():
            return None
        return Conversation.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[Conversation]:
        """All conversations, most recently updated first."""
        conversations = [
            Conversation.model_validate_json(path.read_text(encoding="utf-8"))
            for path in self.directory.glob("*.json")
        ]
        return sorted(conversations, key=lambda c: c.updated_at, reverse=True)

    def delete(self, conversation_id: str) -> None:
        path = self._path(conversation_id)
        if path is not None:
            path.unlink(missing_ok=True)
