"""Tests for ``app.mcp.server``.

The server is tested through a real MCP client connected in memory (no
subprocess, no stdio), so each test sees exactly what an MCP client would.
The docs search is a fake; the source code is a real ``SourceCode`` with keyword
search only, so the embedding model is never loaded.

Tests are grouped in one class per function under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

import datetime

import pytest
from mcp.client import Client

from app.data.source_code import SourceCode
from app.mcp import server as mcp_server
from app.mcp.server import MediasoupData, create_server, load_mediasoup_data, main

REPO_URL = "https://github.com/versatica/mediasoup/blob/v3/"
CODE_URL = "https://example.com/"
# Frontmatter fields like "date" are not passed on to the client.
DOC_RESULT = {"filename": "doc/RTCP.md", "section": "NACK is supported.", "date": datetime.date(2026, 1, 1)}
SOURCE_FILES = {"worker/src/Router.cpp": "int createTransport() {\n  return 1;\n}\n"}
LOAD_ERROR = "Failed to download repository: 503"


class FakeSearch:
    """Stands in for ``RepositorySearch``; records every query."""

    def __init__(self):
        self.queries: list[str] = []

    def hybrid_search(self, query: str) -> list[dict]:
        self.queries.append(query)
        return [DOC_RESULT]


class KeywordSourceCode(SourceCode):
    """The real ``SourceCode``, searching by keyword only so no embedding model is needed."""

    def search(self, query: str) -> list[dict]:
        return self.index.text_search(query)


def _fake_data(search: FakeSearch) -> MediasoupData:
    return MediasoupData(search=search, source_code=KeywordSourceCode(SOURCE_FILES, url_prefix=CODE_URL))


class FakeLoader:
    """Stands in for ``load_mediasoup_data``; counts its calls.

    Args:
        search: The search to return.
        failures: How many calls fail before the first one succeeds.
    """

    def __init__(self, search: FakeSearch, failures: int = 0):
        self.search = search
        self.failures = failures
        self.calls = 0

    def load(self) -> MediasoupData:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError(LOAD_ERROR)
        return _fake_data(self.search)


@pytest.fixture
def search():
    return FakeSearch()


@pytest.fixture
def loader(search):
    return FakeLoader(search)


@pytest.fixture
def server(loader):
    return create_server(loader.load)


class TestCreateServer:
    async def test_list_tools_returns_three_read_only_tools(self, server):
        async with Client(server) as client:
            tools = (await client.list_tools()).tools

            assert [tool.name for tool in tools] == ["search_docs", "search_code", "read_source_file"]
            assert all(tool.annotations.read_only_hint for tool in tools)

    async def test_connect_sends_instructions_to_client(self, server):
        async with Client(server) as client:
            assert "mediasoup" in client.instructions

    async def test_connect_and_list_tools_do_not_load_data(self, server, loader):
        async with Client(server) as client:
            await client.list_tools()

            assert loader.calls == 0

    async def test_several_tool_calls_load_data_once(self, server, loader):
        async with Client(server) as client:
            await client.call_tool("search_docs", {"query": "nack"})
            await client.call_tool("search_code", {"query": "createTransport"})
            await client.call_tool("read_source_file", {"path": "worker/src/Router.cpp"})

            assert loader.calls == 1

    async def test_failed_load_returns_error_message(self, search):
        server = create_server(FakeLoader(search, failures=1).load)

        async with Client(server) as client:
            result = await client.call_tool("search_docs", {"query": "nack"})

            assert result.is_error
            assert f"Could not load the mediasoup docs and code: {LOAD_ERROR}" in result.content[0].text

    async def test_call_after_failed_load_loads_again(self, search):
        loader = FakeLoader(search, failures=1)
        server = create_server(loader.load)

        async with Client(server) as client:
            await client.call_tool("search_docs", {"query": "nack"})
            result = await client.call_tool("search_docs", {"query": "nack"})

            assert not result.is_error
            assert loader.calls == 2

    async def test_search_docs_passes_query_to_search(self, server, search):
        async with Client(server) as client:
            await client.call_tool("search_docs", {"query": "nack"})

            assert search.queries == ["nack"]

    async def test_search_docs_returns_sections_with_github_url(self, server):
        async with Client(server) as client:
            result = await client.call_tool("search_docs", {"query": "nack"})

            assert not result.is_error
            assert result.structured_content == {
                "result": [
                    {"filename": "doc/RTCP.md", "url": f"{REPO_URL}doc/RTCP.md", "section": "NACK is supported."}
                ]
            }

    async def test_search_code_returns_chunks_with_line_links(self, server):
        async with Client(server) as client:
            result = await client.call_tool("search_code", {"query": "createTransport"})

            [chunk] = result.structured_content["result"]
            assert chunk["filename"] == "worker/src/Router.cpp"
            assert (chunk["start_line"], chunk["end_line"]) == (1, 3)
            assert chunk["url"] == f"{CODE_URL}worker/src/Router.cpp#L1-L3"
            assert "return 1;" in chunk["section"]

    async def test_read_source_file_returns_numbered_lines(self, server):
        async with Client(server) as client:
            result = await client.call_tool(
                "read_source_file", {"path": "worker/src/Router.cpp", "start_line": 2, "end_line": 3}
            )

            assert result.structured_content == {"result": "2:   return 1;\n3: }"}

    async def test_read_source_file_with_unknown_path_returns_error_message(self, server):
        async with Client(server) as client:
            result = await client.call_tool("read_source_file", {"path": "worker/src/Missing.cpp"})

            assert result.is_error
            assert "Unknown file 'worker/src/Missing.cpp'" in result.content[0].text


class TestLoadMediasoupData:
    @pytest.fixture
    def loaded(self, monkeypatch):
        """Replaces the mediasoup loaders; records the order of the calls."""
        calls = []

        def fake_refresh_mediasoup_docs():
            calls.append("refresh")

        def fake_load_mediasoup_search():
            calls.append("search")
            return FakeSearch()

        def fake_load_mediasoup_source_code():
            calls.append("code")
            return KeywordSourceCode(SOURCE_FILES, url_prefix=CODE_URL)

        monkeypatch.setattr(mcp_server, "refresh_mediasoup_docs", fake_refresh_mediasoup_docs)
        monkeypatch.setattr(mcp_server, "load_mediasoup_search", fake_load_mediasoup_search)
        monkeypatch.setattr(mcp_server, "load_mediasoup_source_code", fake_load_mediasoup_source_code)
        return calls

    def test_default_uses_cached_docs(self, loaded):
        load_mediasoup_data()

        assert loaded == ["search", "code"]

    def test_refresh_docs_downloads_docs_before_loading(self, loaded):
        load_mediasoup_data(refresh_docs=True)

        assert loaded == ["refresh", "search", "code"]


class FakeServer:
    """Stands in for the ``MCPServer`` from ``create_server``; keeps its data loader."""

    def __init__(self, load_data):
        self.load_data = load_data
        self.running = False

    def run(self):
        self.running = True


class TestMain:
    @pytest.fixture
    def servers(self, monkeypatch):
        """Replaces ``create_server``; returns the list of servers it created."""
        servers = []

        def fake_create_server(load_data):
            server = FakeServer(load_data)
            servers.append(server)
            return server

        monkeypatch.setattr(mcp_server, "create_server", fake_create_server)
        return servers

    @pytest.fixture
    def refresh_flags(self, monkeypatch, search):
        """Replaces ``load_mediasoup_data``; returns the list of ``refresh_docs`` values it was called with."""
        flags = []

        def fake_load_mediasoup_data(refresh_docs):
            flags.append(refresh_docs)
            return _fake_data(search)

        monkeypatch.setattr(mcp_server, "load_mediasoup_data", fake_load_mediasoup_data)
        return flags

    def test_main_runs_server_without_loading_data(self, servers, refresh_flags):
        main([])

        [server] = servers
        assert server.running
        assert refresh_flags == []

    def test_default_loader_uses_cached_docs(self, servers, refresh_flags):
        main([])
        servers[0].load_data()

        assert refresh_flags == [False]

    def test_refresh_docs_flag_is_passed_to_loader(self, servers, refresh_flags):
        main(["--refresh-docs"])
        servers[0].load_data()

        assert refresh_flags == [True]
