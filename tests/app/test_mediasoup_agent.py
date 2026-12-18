"""Tests for ``app.mediasoup_agent``.

No LLM is called: the agent's model is swapped for a ``FunctionModel`` that
behaves like Claude in the app — it first calls the search tool, then answers in
text. The search is a fake that records its queries. Log files go to the
temporary ``log_dir`` from ``tests/conftest.py``.

The doc loaders are tested with a faked GitHub download; cached files go to the
temporary ``cache_dir`` from ``tests/conftest.py``.

Tests are grouped in one class per class under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

import io
import json
import zipfile

import pytest
from anthropic import AsyncAnthropic
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from app.data import data_loader
from app.data.source_code import SourceCode
from app.mediasoup_agent import (
    SOURCE_CODE_INSTRUCTIONS,
    SYSTEM_PROMPT,
    MediasoupAgent,
    is_library_source,
    load_mediasoup_search,
    refresh_mediasoup_docs,
)

SEARCH_TOOL = "mediasoup_hybrid_search"
SEARCH_RESULT = [{"filename": "doc/RTCP.md", "section": "NACK is supported."}]


class FakeSearch:
    """Stands in for ``RepositorySearch``; records every query."""

    def __init__(self):
        self.queries: list[str] = []

    def hybrid_search(self, query: str) -> list[dict]:
        self.queries.append(query)
        return SEARCH_RESULT


def _tool_was_answered(messages: list[ModelMessage]) -> bool:
    """True once the search result has been sent back to the model."""
    return any(isinstance(part, ToolReturnPart) for part in messages[-1].parts)


def _search_then_answer(query: str, answer: str) -> FunctionModel:
    """A fake model: first calls the search tool with ``query``, then replies with ``answer``.

    ``answer`` may contain ``|`` to split the streamed text into chunks.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if _tool_was_answered(messages):
            return ModelResponse(parts=[TextPart(answer.replace("|", ""))])
        return ModelResponse(parts=[ToolCallPart(SEARCH_TOOL, {"query": query})])

    async def stream(messages: list[ModelMessage], info: AgentInfo):
        if _tool_was_answered(messages):
            for chunk in answer.split("|"):
                yield chunk
        else:
            yield {0: DeltaToolCall(name=SEARCH_TOOL, json_args=json.dumps({"query": query}))}

    return FunctionModel(respond, stream_function=stream)


def _text_then_search_then_text(before: str, after: str) -> FunctionModel:
    """A fake streaming model that writes text, then searches, then writes more text."""

    async def stream(messages: list[ModelMessage], info: AgentInfo):
        if _tool_was_answered(messages):
            yield after
        else:
            yield before
            yield {1: DeltaToolCall(name=SEARCH_TOOL, json_args=json.dumps({"query": "nack"}))}

    return FunctionModel(stream_function=stream)


@pytest.fixture
def search() -> FakeSearch:
    return FakeSearch()


@pytest.fixture
def agent(search) -> MediasoupAgent:
    # A dummy key, so creating the client never depends on real credentials.
    return MediasoupAgent(search, client=AsyncAnthropic(api_key="unused"), name="test_agent")


async def _collect(chunks) -> list[str]:
    return [chunk async for chunk in chunks]


class TestMediasoupAgent:
    # ----- Setup -----

    async def test_ask_sends_system_prompt_and_search_tool_to_model(self, agent):
        seen = []

        def respond(messages, info: AgentInfo):
            seen.append(info)
            return ModelResponse(parts=[TextPart("Hi.")])

        with agent.agent.override(model=FunctionModel(respond)):
            await agent.ask("Hello")

        [info] = seen
        assert info.instructions.strip() == SYSTEM_PROMPT.strip()
        assert [tool.name for tool in info.function_tools] == [SEARCH_TOOL]

    async def test_with_source_code_model_also_gets_code_tools_and_instructions(self, search):
        source_code = SourceCode({"worker/src/a.cpp": "int a;"}, url_prefix="https://example.com/")
        agent = MediasoupAgent(search, source_code=source_code, client=AsyncAnthropic(api_key="unused"))
        seen = []

        def respond(messages, info: AgentInfo):
            seen.append(info)
            return ModelResponse(parts=[TextPart("Hi.")])

        with agent.agent.override(model=FunctionModel(respond)):
            await agent.ask("Hello")

        [info] = seen
        assert SOURCE_CODE_INSTRUCTIONS.strip() in info.instructions
        assert [tool.name for tool in info.function_tools] == [
            SEARCH_TOOL,
            "search_mediasoup_source_code",
            "read_mediasoup_source_file",
        ]

    async def test_read_tool_with_unknown_file_asks_model_to_retry(self, search):
        source_code = SourceCode({"worker/src/a.cpp": "int a;"}, url_prefix="https://example.com/")
        agent = MediasoupAgent(search, source_code=source_code, client=AsyncAnthropic(api_key="unused"))
        retries = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            retries.extend(
                part for part in messages[-1].parts if isinstance(part, ToolReturnPart) and part.outcome == "retried"
            )
            if retries:
                return ModelResponse(parts=[TextPart("Done.")])
            return ModelResponse(parts=[ToolCallPart("read_mediasoup_source_file", {"path": "missing.cpp"})])

        with agent.agent.override(model=FunctionModel(respond)):
            await agent.ask("Show me missing.cpp")

        [retry] = retries
        assert "Unknown file 'missing.cpp'" in retry.content

    # ----- ask -----

    async def test_ask_returns_model_answer(self, agent):
        with agent.agent.override(model=_search_then_answer("nack", "NACK is supported.")):
            answer = await agent.ask("Is NACK supported?")

        assert answer == "NACK is supported."

    async def test_ask_search_tool_runs_search_and_returns_results_to_model(self, agent, search):
        results_seen_by_model = []

        def respond(messages, info):
            if _tool_was_answered(messages):
                results_seen_by_model.append(messages[-1].parts[0].content)
                return ModelResponse(parts=[TextPart("Done.")])
            return ModelResponse(parts=[ToolCallPart(SEARCH_TOOL, {"query": "rtcp nack"})])

        with agent.agent.override(model=FunctionModel(respond)):
            await agent.ask("Is NACK supported?")

        assert search.queries == ["rtcp nack"]
        assert results_seen_by_model == [SEARCH_RESULT]

    async def test_ask_writes_one_log_file_with_source(self, agent, log_dir):
        with agent.agent.override(model=_search_then_answer("nack", "Yes.")):
            await agent.ask("Is NACK supported?", source="ai-generated")

        [log_file] = log_dir.iterdir()
        logged = json.loads(log_file.read_text(encoding="utf-8"))
        assert log_file.name.startswith("test_agent_")
        assert logged["source"] == "ai-generated"

    # ----- ask_stream -----

    async def test_ask_stream_yields_answer_in_chunks(self, agent):
        with agent.agent.override(model=_search_then_answer("nack", "NACK |is |supported.")):
            chunks = await _collect(agent.ask_stream("Is NACK supported?"))

        assert "".join(chunks) == "NACK is supported."
        assert len(chunks) > 1

    async def test_ask_stream_text_around_search_is_separated_by_blank_line(self, agent):
        with agent.agent.override(model=_text_then_search_then_text("Let me check.", "Yes, it is.")):
            chunks = await _collect(agent.ask_stream("Is NACK supported?"))

        assert "".join(chunks) == "Let me check.\n\nYes, it is."

    async def test_ask_stream_finished_run_calls_on_finish_with_full_history(self, agent):
        histories = []

        with agent.agent.override(model=_search_then_answer("nack", "Yes.")):
            await _collect(agent.ask_stream("Is NACK supported?", on_finish=histories.append))

        [history] = histories
        assert history[0].parts[-1].content == "Is NACK supported?"
        assert history[-1].parts[-1].content == "Yes."

    async def test_ask_stream_with_history_sends_earlier_messages_to_model(self, agent):
        histories = []
        with agent.agent.override(model=_search_then_answer("nack", "Yes.")):
            await _collect(agent.ask_stream("Is NACK supported?", on_finish=histories.append))
        [first_exchange] = histories

        seen_by_model = []

        async def stream(messages, info):
            seen_by_model.append(messages)
            yield "As I said, yes."

        with agent.agent.override(model=FunctionModel(stream_function=stream)):
            await _collect(agent.ask_stream("Are you sure?", message_history=first_exchange))

        [messages] = seen_by_model
        assert messages[: len(first_exchange)] == first_exchange
        assert messages[-1].parts[-1].content == "Are you sure?"

    async def test_ask_stream_writes_one_log_file(self, agent, log_dir):
        with agent.agent.override(model=_search_then_answer("nack", "Yes.")):
            await _collect(agent.ask_stream("Is NACK supported?"))

        assert len(list(log_dir.iterdir())) == 1

    async def test_custom_log_dir_receives_logs_instead_of_default(self, search, tmp_path, log_dir):
        agent = MediasoupAgent(search, client=AsyncAnthropic(api_key="unused"), log_dir=tmp_path / "answers")

        with agent.agent.override(model=_search_then_answer("nack", "Yes.")):
            await agent.ask("Is NACK supported?")

        assert len(list((tmp_path / "answers").iterdir())) == 1
        assert list(log_dir.iterdir()) == []


# ----- Loading the docs through the cache -----


class FakeGitHub:
    """Replaces ``requests.get`` in the data loader: serves a zip with one Markdown file."""

    def __init__(self, monkeypatch):
        self.downloads = 0
        self.markdown = "# Docs\n\nfirst version"
        monkeypatch.setattr(data_loader.requests, "get", self.get)

    def get(self, url):
        self.downloads += 1
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("mediasoup-v3/README.md", self.markdown)
        return type("Response", (), {"status_code": 200, "content": buffer.getvalue()})()


@pytest.fixture
def github(monkeypatch) -> FakeGitHub:
    return FakeGitHub(monkeypatch)


def _sections(search) -> list[str]:
    return [chunk["section"] for chunk in search.chunks]


class TestLoadMediasoupSearch:
    def test_second_load_uses_cached_docs(self, github):
        load_mediasoup_search()
        github.markdown = "# Docs\n\nsecond version"

        search = load_mediasoup_search()

        assert github.downloads == 1
        assert _sections(search) == ["# Docs\n\nfirst version"]


class TestRefreshMediasoupDocs:
    def test_refresh_makes_next_load_use_new_docs(self, github):
        load_mediasoup_search()
        github.markdown = "# Docs\n\nsecond version"

        refresh_mediasoup_docs()
        search = load_mediasoup_search()

        assert github.downloads == 2
        assert _sections(search) == ["# Docs\n\nsecond version"]


class TestIsLibrarySource:
    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("worker/src/RTC/Transport.cpp", True),
            ("rust/src/router/consumer.rs", True),
            ("node/src/Router.ts", True),
            ("node/src/test/test-Router.ts", False),
            ("worker/fuzzer/src/FuzzerUtils.cpp", False),
            ("worker/src/RTC/README.md", False),
        ],
    )
    def test_path_is_included_only_for_library_code(self, path, expected):
        assert is_library_source(path) is expected
