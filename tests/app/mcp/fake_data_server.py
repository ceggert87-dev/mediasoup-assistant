"""Runs the MCP server over stdio with fake data instead of the mediasoup repository.

Started as a subprocess by ``test_external_app.py``, like an MCP client starts
``uv run mcp-server``. The data comes as one JSON argument:
``{"docs": [<search results>], "files": {<path>: <code>}, "code_url": <url prefix>}``.

Loading the data prints a line, like the real loader can (e.g. for a broken
Markdown file). stdout carries the MCP messages, so the line has to go to
stderr instead.
"""

import json
import sys

from app.data.source_code import SourceCode
from app.mcp.server import MediasoupData, create_server


class FakeSearch:
    """Stands in for ``RepositorySearch``: every query returns ``results``."""

    def __init__(self, results: list[dict]):
        self.results = results

    def hybrid_search(self, query: str) -> list[dict]:
        return self.results


class KeywordSourceCode(SourceCode):
    """The real ``SourceCode``, searching by keyword only so no embedding model is needed."""

    def search(self, query: str) -> list[dict]:
        return self.index.text_search(query)


def load_fake_data() -> MediasoupData:
    data = json.loads(sys.argv[1])
    # flush: otherwise the line stays in Python's output buffer until the process ends,
    # and the test couldn't see where it goes.
    print("Loading fake data", flush=True)
    return MediasoupData(
        search=FakeSearch(data["docs"]),
        source_code=KeywordSourceCode(data["files"], url_prefix=data["code_url"]),
    )


if __name__ == "__main__":
    create_server(load_fake_data).run()
