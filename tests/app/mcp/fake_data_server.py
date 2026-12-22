"""Runs the MCP server over stdio with fake data instead of the mediasoup repository.

Started as a subprocess by ``test_external_app.py``, like an MCP client starts
``uv run mcp-server``. The data comes as one JSON argument:
``{"docs": [<search results>], "files": {<path>: <code>}, "code_url": <url prefix>}``.
"""

import json
import sys

from app.data.source_code import SourceCode
from app.mcp.server import create_server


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


if __name__ == "__main__":
    data = json.loads(sys.argv[1])
    source_code = KeywordSourceCode(data["files"], url_prefix=data["code_url"])
    create_server(FakeSearch(data["docs"]), source_code).run()
