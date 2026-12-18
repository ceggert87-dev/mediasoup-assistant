"""Agent that answers questions about mediasoup using the documentation search."""

from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path

from anthropic import AsyncAnthropic
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import (
    ModelMessage,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.run import AgentRunResultEvent

from app.data.cache import Cache
from app.data.data_loader import download_repo_zip, fetch_documentation_chunks, read_repo_files, read_repo_markdowns
from app.data.search_tools import RepositorySearch
from app.data.source_code import SourceCode, is_supported_source_file
from app.logging.file_logging import log_interaction_to_file

DEFAULT_MODEL = "claude-haiku-5-5"

AGENT_NAME = "mediasoup_agent_v9"  # also the prefix of its log files

REPO_OWNER = "versatica"
REPO_NAME = "mediasoup"
REPO_BRANCH = "v3"
REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}/blob/{REPO_BRANCH}/"

# The library code: the C++ worker and the Node.js and Rust APIs, without tests and fuzzers.
LIBRARY_SOURCE_DIRS = ("worker/src/", "worker/include/", "node/src/", "rust/src/")
EXCLUDED_SOURCE_DIRS = {"test", "tests", "fuzzer"}


def is_library_source(path: str) -> bool:
    """True for source files of the mediasoup library itself (``path`` is relative to the repository root)."""
    return (
        path.startswith(LIBRARY_SOURCE_DIRS)
        and is_supported_source_file(path)
        and EXCLUDED_SOURCE_DIRS.isdisjoint(path.split("/"))
    )


def refresh_mediasoup_docs(cache: Cache | None = None) -> None:
    """Download the mediasoup docs again, replacing the cached copy."""
    download_repo_zip(REPO_OWNER, REPO_NAME, REPO_BRANCH, cache=cache or Cache(), refresh=True)


def load_mediasoup_documents(cache: Cache | None = None) -> list[dict]:
    """Every Markdown file of the mediasoup docs (downloaded only if not cached yet)."""
    return read_repo_markdowns(REPO_OWNER, REPO_NAME, REPO_BRANCH, cache=cache or Cache())


def load_mediasoup_search(cache: Cache | None = None) -> RepositorySearch:
    """Build a search index over the mediasoup docs.

    The docs and their embeddings are downloaded and computed only once and then
    read from ``cache`` (default: ``.cache/``); see ``refresh_mediasoup_docs``.
    """
    cache = cache or Cache()
    chunks = fetch_documentation_chunks(REPO_OWNER, REPO_NAME, REPO_BRANCH, cache=cache)
    return RepositorySearch(chunks, cache=cache)


def load_mediasoup_source_code(cache: Cache | None = None) -> SourceCode:
    """The mediasoup library code, searchable and readable by path.

    Shares the downloaded repository with the docs; the search index (and its
    cached embeddings) is only built when the code is first searched.
    """
    cache = cache or Cache()
    files = read_repo_files(REPO_OWNER, REPO_NAME, REPO_BRANCH, include=is_library_source, cache=cache)
    return SourceCode(files, url_prefix=REPO_URL, cache=cache)


SYSTEM_PROMPT = """
You are a helpful assistant for software developers using mediasoup from versatica.
mediasoup is a WebRTC SFU library that can be used to do video conferences with multiple users.
Its repository contains a changelog and details about various implementation details, such as
packet structure, building commands or fuzzing for tests.

Always search for relevant information in the documentation before answering.
Make sure no information is omitted without warning the user about it, and always tell them the source of your information.
The source should have the prefix "https://github.com/versatica/mediasoup/blob/v3/" so users can read it in their browser.
If the first search doesn't give you enough information, try different search terms (at least 3 times) before giving an answer.
Make sure to not unnecessarily repeat the same terms during your additional attempts and vary the wording.
Correct information is crucial, so reflect any information accurately and don't claim knowledge you do not have.

Make multiple searches if needed to provide comprehensive answers.
"""

SOURCE_CODE_INSTRUCTIONS = """
You can also search and read mediasoup's source code (C++ worker, Node.js and Rust libraries).
Only do so when the documentation doesn't answer the question, or when the user asks about implementation details.
Read more of a file when a search result is cut off or you need the surrounding code.
Say clearly which parts of your answer come from the code rather than the documentation, and link to the
code with the "url" of the search result (it points to the exact lines).
"""


class MediasoupAgent:
    """Answer prompts about mediasoup with a pydantic-ai agent that can search the docs.

    Args:
        search: Search index over the mediasoup documentation chunks.
        source_code: If given, the agent can also search and read the source code
            when the docs aren't enough.
        client: Anthropic client to use. Defaults to a new ``AsyncAnthropic()``.
        model: Model name. Defaults to ``DEFAULT_MODEL``.
        name: Agent name, also used in the log file names.
        instructions: Agent instructions. Defaults to ``SYSTEM_PROMPT``.
        log_dir: Folder for the interaction logs. Defaults to ``logs/``.
    """

    def __init__(
            self,
            search: RepositorySearch,
            source_code: SourceCode | None = None,
            client: AsyncAnthropic | None = None,
            model: str = DEFAULT_MODEL,
            name: str = AGENT_NAME,
            instructions: str = SYSTEM_PROMPT,
            log_dir: Path | None = None,
    ):
        self.log_dir = log_dir

        def mediasoup_hybrid_search(query: str) -> list[dict]:
            """Search the mediasoup documentation.

            Args:
                query: Search query text to look up in the mediasoup documentation.
            """
            return search.hybrid_search(query)

        tools = [mediasoup_hybrid_search]
        if source_code is not None:
            tools += _source_code_tools(source_code)
            instructions += SOURCE_CODE_INSTRUCTIONS

        client = client or AsyncAnthropic()
        agent_model = AnthropicModel(model, provider=AnthropicProvider(anthropic_client=client))
        self.agent = Agent(
            name=name,
            instructions=instructions,
            tools=tools,
            model=agent_model,
        )

    async def ask(self, prompt: str, source: str = "user") -> str:
        """Answer ``prompt`` and log the interaction to a file.

        Args:
            prompt: The question to answer.
            source: Where the prompt came from, stored in the log
                (e.g. ``"user"`` or ``"ai-generated"``).

        Returns:
            The agent's answer.
        """
        result = await self.agent.run(user_prompt=prompt)
        log_interaction_to_file(self.agent, result.new_messages(), source=source, log_dir=self.log_dir)
        return result.output

    async def ask_stream(
            self,
            prompt: str,
            source: str = "user",
            message_history: Sequence[ModelMessage] | None = None,
            on_finish: Callable[[list[ModelMessage]], None] | None = None,
    ) -> AsyncIterator[str]:
        """Answer ``prompt``, yielding the text as the model generates it.

        Search tool calls still run in between; while they do, nothing is
        yielded. The interaction is logged once the run has finished.

        Args:
            prompt: The question to answer.
            source: Where the prompt came from, stored in the log.
            message_history: Earlier messages of the conversation, so the
                agent can answer follow-up questions.
            on_finish: Called after the run with the full message history
                (earlier messages plus this run), e.g. to save it.

        Yields:
            Chunks of the answer text.
        """
        text_emitted = False
        async with self.agent.run_stream_events(
                user_prompt=prompt, message_history=message_history
        ) as events:
            async for event in events:
                if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                    # A new text block, e.g. after a tool call: keep it apart from the previous one.
                    chunk = ("\n\n" if text_emitted else "") + event.part.content
                elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                    chunk = event.delta.content_delta
                elif isinstance(event, AgentRunResultEvent):
                    log_interaction_to_file(
                        self.agent, event.result.new_messages(), source=source, log_dir=self.log_dir
                    )
                    if on_finish is not None:
                        on_finish(event.result.all_messages())
                    continue
                else:
                    continue

                if chunk:
                    text_emitted = True
                    yield chunk


def _source_code_tools(source_code: SourceCode) -> list[Callable]:
    """The agent's tools for searching and reading ``source_code``."""

    def search_mediasoup_source_code(query: str) -> list[dict]:
        """Search the mediasoup source code. Only use it when the documentation isn't enough.

        Args:
            query: What to look for: a description of the behaviour or names of classes and functions.
        """
        return source_code.search(query)

    def read_mediasoup_source_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read lines of a mediasoup source file, e.g. the code around a search result.

        Args:
            path: The file's "filename" from a search result, e.g. "worker/src/RTC/Transport.cpp".
            start_line: First line to read (1-based).
            end_line: Last line to read; at most 200 lines are returned per call.
        """
        try:
            return source_code.read(path, start_line, end_line)
        except ValueError as error:
            raise ModelRetry(str(error)) from error

    return [search_mediasoup_source_code, read_mediasoup_source_file]
