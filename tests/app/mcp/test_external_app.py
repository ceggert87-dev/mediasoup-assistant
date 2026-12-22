"""The MCP server as an external app uses it.

The external app is a pydantic-ai agent that starts the server as a subprocess
and talks to it over stdio, like Claude Code does with ``uv run mcp-server``.
The subprocess runs ``fake_data_server.py``, the real server with fake data.
No LLM is called.

Each test starts a new subprocess, which takes a few seconds; skip these tests
with ``-m "not integration"``.

Tests are grouped in one class per scenario. Test names follow
``test_<scenario>_<expected_result>``.
"""

import json
import sys
from pathlib import Path

import pytest
from fastmcp.client.transports import StdioTransport
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

pytestmark = pytest.mark.integration

SERVER_SCRIPT = Path(__file__).with_name("fake_data_server.py")
# Seconds the server may take to start and answer the MCP handshake. Increased for the CI.
SERVER_STARTUP_TIMEOUT = 30
SERVER_DATA = {
    "docs": [{"filename": "doc/RTCP.md", "section": "NACK is supported."}],
    "files": {"worker/src/Router.cpp": "int createTransport() {\n  return 1;\n}\n"},
    "code_url": "https://example.com/",
}


class ToolThenAnswer:
    """A fake model: calls ``tool`` with ``args``, then answers with the tool's reply.

    Records the names of the tools the agent offered it and the outcome of the reply:
    ``"success"``, or ``"retried"`` when the tool failed and the model should try again.
    """

    def __init__(self, tool: str, args: dict):
        self.tool = tool
        self.args = args
        self.offered_tools: list[str] = []
        self.reply_outcome: str | None = None

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.offered_tools = [tool.name for tool in info.function_tools]
        replies = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if replies:
            self.reply_outcome = replies[0].outcome
            return ModelResponse(parts=[TextPart(str(replies[0].content))])
        return ModelResponse(parts=[ToolCallPart(self.tool, self.args)])


async def _ask_external_app(model: ToolThenAnswer, server_log: Path | None = None) -> str:
    """Run an agent that uses the MCP server (started as a subprocess) as its only tools.

    Args:
        model: The fake model of the agent.
        server_log: If given, the server's stderr is written to this file.
    """
    server = StdioTransport(
        command=sys.executable,
        args=[str(SERVER_SCRIPT), json.dumps(SERVER_DATA)],
        log_file=server_log,
    )
    agent = Agent(FunctionModel(model.respond), toolsets=[MCPToolset(server, init_timeout=SERVER_STARTUP_TIMEOUT)])
    result = await agent.run("A question about mediasoup")
    return result.output


class TestExternalApp:
    async def test_connect_offers_server_tools_to_model(self):
        model = ToolThenAnswer("search_docs", {"query": "nack"})

        await _ask_external_app(model)

        assert model.offered_tools == ["search_docs", "search_code", "read_source_file"]

    async def test_search_docs_answer_contains_github_url(self):
        model = ToolThenAnswer("search_docs", {"query": "nack"})

        answer = await _ask_external_app(model)

        assert model.reply_outcome == "success"
        assert "https://github.com/versatica/mediasoup/blob/v3/doc/RTCP.md" in answer
        assert "NACK is supported." in answer

    async def test_read_unknown_file_error_is_sent_back_to_model_for_retry(self):
        model = ToolThenAnswer("read_source_file", {"path": "worker/src/Missing.cpp"})

        answer = await _ask_external_app(model)

        assert model.reply_outcome == "retried"
        assert "Unknown file 'worker/src/Missing.cpp'" in answer

    async def test_output_while_loading_data_goes_to_stderr(self, tmp_path):
        server_log = tmp_path / "server.log"

        await _ask_external_app(ToolThenAnswer("search_docs", {"query": "nack"}), server_log=server_log)

        assert "Loading fake data" in server_log.read_text()
