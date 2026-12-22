"""MCP server that lets other AI agents search the mediasoup docs and source code.

Run it with ``uv run mcp-server``. It speaks MCP over stdio: an MCP client (e.g.
Claude Code) starts it as a child process and sends requests on its stdin, so it
is not meant to be run by hand. The server makes no LLM calls itself: the
client's model decides which tools to call.

The server answers the client's handshake right away and loads the docs and code
on the first tool call, so a slow load (e.g. the first download) can't make the
client give up on connecting. The docs are cached in ``.cache/``;
``--refresh-docs`` downloads them again on that first call.
"""

import argparse
import functools
import threading
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from typing import TypedDict

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from app.data.search_tools import RepositorySearch
from app.data.source_code import SourceCode
from app.mediasoup_agent import (
    REPO_URL,
    load_mediasoup_search,
    load_mediasoup_source_code,
    refresh_mediasoup_docs,
)

SERVER_NAME = "mediasoup"

INSTRUCTIONS = """
Search and read the documentation and source code of mediasoup, a WebRTC SFU library by versatica.
Search the documentation first; search the source code only when the docs don't answer the question
or for implementation details. Every result has a "url" to cite as the source.
"""

# The tools only read data, and the same arguments always give the same result.
READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)


@dataclass
class MediasoupData:
    """Everything the tools search and read."""

    search: RepositorySearch
    source_code: SourceCode


class DocResult(TypedDict):
    """A section of a mediasoup documentation file."""

    filename: str
    url: str
    section: str


class CodeResult(TypedDict):
    """A function, class or other piece of a mediasoup source file."""

    filename: str
    start_line: int
    end_line: int
    url: str
    section: str


def create_server(load_data: Callable[[], MediasoupData]) -> MCPServer:
    """An MCP server with tools to search the docs and to search and read the source code.

    Args:
        load_data: Loads the docs and code. Called on the first tool call, not when the
            server starts; called again on the next tool call if it fails.
    """
    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS, version=version("app"))
    # The SDK runs each tool call in a worker thread. The lock lets one call at a time
    # use the data, so parallel first calls don't load the data or the embedding model twice.
    lock = threading.Lock()

    @functools.cache  # loads once; an exception isn't cached, so the next call tries again
    def get_data() -> MediasoupData:
        try:
            return load_data()
        except Exception as error:
            # A ToolError's message reaches the client; any other exception would only
            # show up there as "Error executing tool ...".
            raise ToolError(f"Could not load the mediasoup docs and code: {error}") from error

    @server.tool(annotations=READ_ONLY)
    def search_docs(query: str) -> list[DocResult]:
        """Search the mediasoup documentation (changelog, guides, protocol and build notes).

        Combines keyword and semantic search; results are sections of Markdown files, best match first.

        Args:
            query: What to look for, e.g. "When was Node 18 support dropped?" or "NACK".
        """
        with lock:
            results = get_data().search.hybrid_search(query)
        return [
            DocResult(filename=r["filename"], url=f"{REPO_URL}{r['filename']}", section=r["section"])
            for r in results
        ]

    @server.tool(annotations=READ_ONLY)
    def search_code(query: str) -> list[CodeResult]:
        """Search the mediasoup source code: the C++ worker and the Node.js and Rust libraries.

        Results are whole functions or classes with their file, line range and a link to the exact lines.
        Use read_source_file to see more of a file.

        Args:
            query: What to look for: a description of the behaviour or names of classes and functions.
        """
        with lock:
            results = get_data().source_code.search(query)
        return [
            CodeResult(
                filename=r["filename"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                url=r["url"],
                section=r["section"],
            )
            for r in results
        ]

    @server.tool(annotations=READ_ONLY)
    def read_source_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read lines of a mediasoup source file, each prefixed with its line number.

        At most 200 lines are returned per call; call again from the last line to read on.

        Args:
            path: The file's "filename" from a search_code result, e.g. "worker/src/RTC/Transport.cpp".
            start_line: First line to read (1-based).
            end_line: Last line to read (inclusive). Defaults to the end of the file.
        """
        with lock:
            source_code = get_data().source_code
        try:
            return source_code.read(path, start_line, end_line)
        except ValueError as error:
            # A ToolError's message reaches the client, so its model can correct the call.
            raise ToolError(str(error)) from error

    return server


def load_mediasoup_data(refresh_docs: bool = False) -> MediasoupData:
    """Load the mediasoup docs and code, from the cache if possible."""
    if refresh_docs:
        refresh_mediasoup_docs()
    return MediasoupData(search=load_mediasoup_search(), source_code=load_mediasoup_source_code())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--refresh-docs", action="store_true", help="download the docs again instead of using the cached copy"
    )
    args = parser.parse_args(argv)

    def load_data() -> MediasoupData:
        return load_mediasoup_data(refresh_docs=args.refresh_docs)

    # The data is loaded during a tool call, while the server runs. stdout carries the MCP
    # messages, and while serving the SDK sends anything else printed there to stderr.
    server = create_server(load_data)
    server.run()


if __name__ == "__main__":
    main()
