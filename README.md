# mediasoup assistant

An AI chat assistant that answers questions about [mediasoup](https://github.com/versatica/mediasoup), citing sources in the documentation and code.

> [!WARNING]  
> This project is for learning purposes only and was created as part of the [AI Hero: 7-Day AI Agents Crash-Course](https://aishippinglabs.com/courses/aihero).
> It is not actively maintained.

[![Tests](https://github.com/ceggert87-dev/mediasoup-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/ceggert87-dev/mediasoup-assistant/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.15%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)
![Claude](https://img.shields.io/badge/LLM-Claude-d97757)

## Overview

mediasoup has grown into a rather complex library where navigating the code and documentation can be time-consuming.

This assistant does the searching for you:

1. Downloads the `versatica/mediasoup` repository and splits every Markdown file into sections at its headings.
2. Splits the library code (C++ worker, Node.js and Rust) into whole functions and classes with tree-sitter.
3. Indexes both with **hybrid search** (keyword + semantic embeddings).
4. A Claude agent (Haiku 5.5, via pydantic-ai) answers with **GitHub links to its sources**. It has three tools: search the docs, search the code, and read a source file. It searches the docs first and only uses the code when the docs aren't enough.

![Streamlit chat UI](docs/screenshot.png)

## Features

- 💬 **Two interfaces**: a Streamlit web chat and a terminal chat
- 🔌 **MCP server**: other AI agents (e.g. Claude Code) can search the docs and code themselves
- 🔎 **Hybrid search** using [minsearch](https://github.com/alexeygrigorev/minsearch) and [sentence-transformers](https://www.sbert.net) embeddings
- 🔗 **Cited answers** with links to the source files on GitHub
- 🧩 **Source code as a fallback**: code split into whole functions and classes with [tree-sitter](https://tree-sitter.github.io), searched only when the docs aren't enough
- 🧵 **Follow-up questions**: the agent keeps the full conversation as context
- 🗂️ **Chat history**: saved locally, reopened from the sidebar or by URL (`?chat=<id>`)
- ⚡ **Streaming answers**, shown token by token
- 📝 **Interaction logs**: one JSON file per answer in `logs/`
- 💾 **Local cache**: the docs and their embeddings are downloaded and computed once, then reused from `.cache/`

## Requirements

- Python **3.15 or newer** (uv installs it for you)
- [uv](https://docs.astral.sh/uv/)
- A Claude Platform account, signed in with the [`ant` CLI](https://platform.claude.com/docs/en/manage-claude/authentication#sign-in-with-the-cli)
- An internet connection on the first run (fetches the docs from GitHub and the embedding model from Hugging Face; both are cached afterwards)

## Installation

```bash
git clone https://github.com/ceggert87-dev/mediasoup-assistant.git
cd mediasoup-assistant
uv sync

# Sign in to Claude (once per machine)
brew install anthropics/tap/ant   # macOS; other platforms: see the docs link above
ant auth login
```

The Anthropic SDK picks up the stored login automatically, so no API key is needed.

<details>
<summary>Without uv (pip)</summary>

```bash
python3.15 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run the commands below without the `uv run` prefix.
</details>

## Usage

| Command | What it does |
|---|---|
| `uv run app` | Starts the Streamlit web chat (http://localhost:8501) |
| `uv run console` | Starts the chat in the terminal (`stop`, `quit` or Ctrl-D to exit) |
| `uv run mcp-server` | MCP server for other AI agents, started by an MCP client, see [MCP server](#mcp-server) |

For the evaluation commands (`eval-answers`, `eval-judge`, `eval-viewer`, `eval-search`), see [Evaluation](#evaluation).

### Documentation cache

The first run downloads the mediasoup docs and embeds them; both are stored in `.cache/` and reused by every later run. The docs are **only downloaded again when you ask for it**:

| Where | How |
|---|---|
| Web chat | **Refresh docs** button in the sidebar |
| `console`, `mcp-server`, `eval-answers`, `eval-search` | `--refresh-docs` flag, e.g. `uv run console --refresh-docs` |

The source code comes from the same download, so it is cached and refreshed together with the docs. Embeddings never need a manual refresh: they are stored per embedding model and doc content, so new docs or code, or a different `MODEL_NAME` / `CODE_MODEL_NAME`, are embedded again automatically. If a refresh fails (e.g. offline), the cached copy is kept. To start over, delete `.cache/`.

Streamlit options are passed through:

```bash
uv run app --server.port 8502
```

Terminal example:

```text
$ uv run console
Loading mediasoup documentation...
Ask a question about mediasoup. Type "stop" or "quit" to exit.

> When was the support of Node 18 dropped?
```

### MCP server

The [Model Context Protocol](https://modelcontextprotocol.io) (MCP) lets an AI app use tools from another program. `uv run mcp-server` offers the assistant's search to any MCP client, such as Claude Code or Claude Desktop:

| Tool | What it does |
|---|---|
| `search_docs(query)` | Hybrid search over the docs; returns sections with a GitHub link |
| `search_code(query)` | Hybrid search over the library code; returns whole functions and classes with a link to the exact lines |
| `read_source_file(path, start_line, end_line)` | Reads up to 200 numbered lines of a source file |

The server only searches: it calls no LLM, so it needs no Claude login. The client's own model decides which tools to call and writes the answer.

It uses the **stdio** transport: the client starts the server as a child process and sends MCP messages on its stdin and stdout. It runs locally, one server per client session. To add it to Claude Code, run this in the project folder:

```bash
claude mcp add mediasoup -- uv run --directory "$(pwd)" mcp-server
```

Then ask Claude Code something like *"Use the mediasoup tools: how does mediasoup handle NACK?"*. `/mcp` in Claude Code shows whether the server is connected.

For other clients, configure the command `uv` with the arguments `run --directory /path/to/mediasoup-assistant mcp-server`.

The server loads the docs and code from `.cache/` when it starts. Run `uv run console` once first, so the download isn't part of the server's startup. The first search of each kind loads its embedding model, which takes a few seconds. If the docs or code haven't been embedded yet, it embeds all of them first, which can take minutes. The code is in `src/app/mcp/server.py`.

### Configuration

| Setting | Where |
|---|---|
| Claude credentials (required) | `ant auth login` (an `ANTHROPIC_API_KEY` env var overrides it) |
| LLM model | `DEFAULT_MODEL` in `src/app/mediasoup_agent.py` |
| Source repo / branch | `REPO_*` constants in `src/app/mediasoup_agent.py` |
| Embedding model (docs) | `MODEL_NAME` in `src/app/data/search_tools.py` |
| Embedding model (code) | `CODE_MODEL_NAME` in `src/app/data/source_code.py` |
| Which code is searchable | `LIBRARY_SOURCE_DIRS` / `EXCLUDED_SOURCE_DIRS` in `src/app/mediasoup_agent.py` |
| Cache folder | `CACHE_DIR` in `src/app/data/cache.py` |
| Judge model | `JUDGE_MODEL` in `src/app/evaluation/judge.py` |
| UI theme | `.streamlit/config.toml` |

### Project structure

```text
src/app/
├── main.py, mediasoup_agent.py  # Terminal chat and the agent
├── ui/          # Streamlit app
├── mcp/         # MCP server for other AI agents
├── data/        # Loading, caching, chunking and searching the docs and code; chat storage
├── logging/     # Interaction logs
└── evaluation/  # Offline evaluation of the agent (not used by the app)
tests/           # Automated pytest tests, mirroring src/
docs/            # Screenshots for this README
.github/workflows/  # Runs the tests on every pull request
```

## Tests

Tests use [pytest](https://docs.pytest.org) and live in `tests/`, which mirrors `src/` (e.g. `src/app/data/data_loader.py` → `tests/app/data/test_data_loader.py`). Tests are grouped in one `Test<FunctionName>` class per function, with names like `test_<scenario>_<expected_result>`.

Tests never call the Claude API: they swap the agent's model for pydantic-ai's [`TestModel` / `FunctionModel`](https://ai.pydantic.dev/testing/), and `tests/conftest.py` blocks real model requests.

```bash
uv run pytest                     # all tests
uv run pytest -m "not network"    # skip tests that need internet access
uv run pytest -m "not integration"  # skip the slower tests that start the MCP server as a subprocess
```

The MCP server is tested in two ways: `tests/app/mcp/test_server.py` connects an MCP client in memory, and `tests/app/mcp/test_external_app.py` simulates an external app. That one is a pydantic-ai agent that starts the server over stdio, like Claude Code does, and uses its tools.

GitHub Actions runs the same tests (without the network test) on every pull request and after each merge into `main`, see `.github/workflows/tests.yml`. The result shows up as a check on the pull request.

How good the agent's answers are is measured separately, see [Evaluation](#evaluation).

## Evaluation

Two separate checks, both kept in `src/app/evaluation/` and never used by the app itself:

| Check | What it measures | Cost |
|---|---|---|
| [Answer quality](#answer-quality) | Claude grades the agent's answers against a checklist | Calls Claude for every question |
| [Search quality](#search-quality) | You read the search results for a fixed set of queries | Free, no LLM |

### Answer quality

```mermaid
flowchart LR
    D[mediasoup docs] --> G["Generated questions<br>evaluations/questions.json"]
    M["Manual questions<br>MANUAL_QUESTIONS"] --> A
    G --> A["Agent answers<br>eval-answers → evaluations/answers/"]
    A --> J["LLM judge grades<br>eval-judge → evaluations/*.csv"]
    J --> V["Browse results<br>eval-viewer"]
```

**Question sets.** There are two; add `--manual` to both commands for the hand-written set:

| Set | Where the questions come from | Answer them | Grade them |
|---|---|---|---|
| Generated | Claude writes them from the docs on the first run; saved in `evaluations/questions.json` and reused | `uv run eval-answers` | `uv run eval-judge` |
| Manual | `MANUAL_QUESTIONS` in `src/app/evaluation/answer_questions.py`: known pitfalls and questions only the source code answers | `uv run eval-answers --manual` | `uv run eval-judge --manual` |

> [!IMPORTANT]
> The judge grades **all** logged answers of the current `AGENT_NAME` for the chosen set, including those from earlier runs. Use `--clear-answers` to start fresh, or bump `AGENT_NAME` in `src/app/mediasoup_agent.py` when comparing agent versions.

**Basic run:**

```bash
uv run eval-answers && uv run eval-judge && uv run eval-viewer
```

The viewer shows the pass rate per check; click a check to see which answers failed it and why. It compares the selected run with the run before it.

![Streamlit Evaluation UI](docs/eval-screenshot.png)

**Options of `uv run eval-answers`:**

| Option | Effect |
|---|---|
| `--manual` | Answer the manual questions instead of the generated ones |
| `--limit N` | Answer only the first N questions, e.g. `--limit 5` for a quick try |
| `--regenerate-questions` | Replace `evaluations/questions.json` with a new set first |
| `--clear-answers` | Delete this agent's earlier answers for the chosen set first (asks for confirmation) |
| `-y`, `--yes` | With `--clear-answers`: don't ask |
| `--refresh-docs` | Download the latest docs and code instead of using the cached copy |

**Options of `uv run eval-judge`:**

| Option | Effect |
|---|---|
| `--manual` | Grade the answers to the manual questions instead of the generated ones |

The judge's checklist is in `src/app/evaluation/judge.py`.

**Latest results** (agent v9, all 11 manual questions, graded by Claude Sonnet 5.5): overall score **0.86** out of 1. All checks passed for every answer, except clarity (10 of 11) and completeness (9 of 11).

### Search quality

Prints the results of fixed queries so you can judge their relevance yourself:

```bash
uv run eval-search                # docs, hybrid search (default)
uv run eval-search text vector    # docs, compare single strategies
uv run eval-search all            # docs, all strategies
uv run eval-search --code         # source code instead; prints file, lines and enclosing definition per result
```

`--refresh-docs` downloads the latest docs and code first. Notes from earlier runs are in the docstring of `src/app/evaluation/search_eval.py`.

## Roadmap

- [ ] Add a web-search to look things up in the official documentation if something cannot be fully answered

## FAQ / Troubleshooting

**The first start is slow.**
The first start downloads the mediasoup repository and the embedding models, then embeds every docs section and code chunk. Later starts read all of this from the caches (`.cache/` and Hugging Face's `~/.cache/huggingface/`) and only load the models.

**`Failed to download repository: <status>`**
GitHub could not be reached, or the repo or branch name is wrong. Check your connection and the `REPO_*` constants.

**Authentication error from Anthropic**
Run `ant auth status` to see which credentials are in use, and `ant auth login` to sign in again. If an old `ANTHROPIC_API_KEY` is set in your shell, it overrides the CLI login, so unset it.

**Where is my data stored?**
Chats are saved in `conversations/` and interaction logs in `logs/`, both in the current working directory. Both may contain private questions, so both folders are git-ignored. Evaluation questions, answers and judge results are saved in `evaluations/`, separate from chat logs. It's git-ignored too, since a new evaluation run is cheap. The downloaded repository and the embeddings are in `.cache/`, which can be deleted at any time.

## Contributing

This is a one-off personal course project for learning purposes with little actual use, so outside contributions aren't expected or desired.

## Credits

- [AI Hero course](https://aishippinglabs.com/courses/aihero/) by AI Shipping Labs, which this project is built in (large parts of the code are directly taken from it)
- [mediasoup](https://mediasoup.org) by Versatica, whose documentation this assistant answers questions about
- [pydantic-ai](https://ai.pydantic.dev), [Anthropic Claude](https://www.anthropic.com), [minsearch](https://github.com/alexeygrigorev/minsearch), [sentence-transformers](https://www.sbert.net), [tree-sitter](https://tree-sitter.github.io), [Streamlit](https://streamlit.io)
