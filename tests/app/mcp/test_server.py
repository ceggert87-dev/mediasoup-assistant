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
from app.mcp.server import create_server, load_server, main

REPO_URL = "https://github.com/versatica/mediasoup/blob/v3/"
CODE_URL = "https://example.com/"
# Frontmatter fields like "date" are not passed on to the client.
DOC_RESULT = {"filename": "doc/RTCP.md", "section": "NACK is supported.", "date": datetime.date(2026, 1, 1)}
SOURCE_FILES = {"worker/src/Router.cpp": "int createTransport() {\n  return 1;\n}\n"}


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


@pytest.fixture
def search():
    return FakeSearch()


@pytest.fixture
def server(search):
    return create_server(search, KeywordSourceCode(SOURCE_FILES, url_prefix=CODE_URL))


class TestCreateServer:
    async def test_list_tools_returns_three_read_only_tools(self, server):
        async with Client(server) as client:
            tools = (await client.list_tools()).tools

            assert [tool.name for tool in tools] == ["search_docs", "search_code", "read_source_file"]
            assert all(tool.annotations.read_only_hint for tool in tools)

    async def test_connect_sends_instructions_to_client(self, server):
        async with Client(server) as client:
            assert "mediasoup" in client.instructions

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


class TestLoadServer:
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
        load_server()

        assert loaded == ["search", "code"]

    def test_refresh_docs_downloads_docs_before_loading(self, loaded):
        load_server(refresh_docs=True)

        assert loaded == ["refresh", "search", "code"]


class FakeServer:
    def __init__(self):
        self.running = False

    def run(self):
        self.running = True


class TestMain:
    def test_main_runs_loaded_server(self, monkeypatch):
        server = FakeServer()
        monkeypatch.setattr(mcp_server, "load_server", lambda refresh_docs: server)

        main([])

        assert server.running

    def test_refresh_docs_flag_is_passed_to_loader(self, monkeypatch):
        flags = []

        def fake_load_server(refresh_docs):
            flags.append(refresh_docs)
            return FakeServer()

        monkeypatch.setattr(mcp_server, "load_server", fake_load_server)

        main(["--refresh-docs"])

        assert flags == [True]

    def test_output_while_loading_goes_to_stderr_not_stdout(self, monkeypatch, capsys):
        def load_server(refresh_docs):
            print("Error processing doc/broken.md")
            return FakeServer()

        monkeypatch.setattr(mcp_server, "load_server", load_server)

        main([])

        output = capsys.readouterr()
        assert output.out == ""
        assert "Error processing doc/broken.md" in output.err
