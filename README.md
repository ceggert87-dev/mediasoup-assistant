# mediasoup assistant

An AI chat assistant that answers questions about [mediasoup](https://github.com/versatica/mediasoup) and links each answer to the documentation it came from.

![Python](https://img.shields.io/badge/python-3.15%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)
![Claude](https://img.shields.io/badge/LLM-Claude-d97757)

## Overview

mediasoup's documentation is spread over multiple Markdown files in its repository (changelog, build steps, packet structure, fuzzing, …). Finding the right passage takes time.

This assistant does the searching for you:

1. Downloads every Markdown file from the `versatica/mediasoup` repository and splits it into sections.
2. Indexes the sections with **hybrid search** (keyword + semantic embeddings).
3. A Claude agent searches the index, often several times per question, and writes an answer that includes **GitHub links to its sources**.
4. When the docs don't answer a question, the agent can also **search and read the source code** (C++ worker, Node.js and Rust libraries) and link to the exact lines.

![Streamlit chat UI](docs/screenshot.png)

## Features

- 💬 **Two interfaces**: a Streamlit web chat and a terminal chat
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
git clone <this-repo-url>
cd app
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

For the evaluation commands (`eval-answers`, `eval-judge`, `eval-viewer`, `eval-search`), see [Evaluation](#evaluation).

### Documentation cache

The first run downloads the mediasoup docs and embeds them; both are stored in `.cache/` and reused by every later run. The docs are **only downloaded again when you ask for it**:

| Where | How |
|---|---|
| Web chat | **Refresh docs** button in the sidebar |
| `console`, `eval-answers`, `eval-search` | `--refresh-docs` flag, e.g. `uv run console --refresh-docs` |

The source code comes from the same download, so it is cached and refreshed together with the docs. Embeddings never need a manual refresh: they are stored per embedding model and doc content, so new docs or a different `MODEL_NAME` are embedded again automatically. If a refresh fails (e.g. offline), the cached copy is kept. To start over, delete `.cache/`.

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
├── ui/       # Streamlit app
├── data/     # Loading, caching, chunking and searching the docs; chat storage
├── logging/  # Interaction logs
└── evaluation/  # Offline evaluation of the agent (not used by the app)
tests/        # Automated pytest tests
```

## Tests

Tests use [pytest](https://docs.pytest.org) and live in `tests/`, which mirrors `src/` (e.g. `src/app/data/data_loader.py` → `tests/app/data/test_data_loader.py`). Tests are grouped in one `Test<FunctionName>` class per function, with names like `test_<scenario>_<expected_result>`.

Tests never call the Claude API: they swap the agent's model for pydantic-ai's [`TestModel` / `FunctionModel`](https://ai.pydantic.dev/testing/), and `tests/conftest.py` blocks real model requests.

```bash
uv run pytest                     # all tests
uv run pytest -m "not network"    # skip tests that need internet access
```

How good the agent's answers are is measured separately, see [Evaluation](#evaluation).

## Evaluation

A separate step before improving the agent, kept in `src/app/evaluation/` and never used by the app itself. It calls Claude, so each run costs money.

```mermaid
flowchart LR
    D[mediasoup docs] --> Q["1 · LLM generates questions<br>evaluations/questions.json"]
    Q --> A["2 · Agent answers<br>evaluations/answers/"]
    A --> J["3 · LLM judge grades<br>evaluations/*.csv"]
    J --> V["4 · Browse results<br>eval-viewer"]
```

| Step | Command | Result |
|---|---|---|
| 1 + 2. Generate questions, let the agent answer | `uv run eval-answers` | `evaluations/questions.json` (reused), `evaluations/answers/` |
| 3. Grade the answers | `uv run eval-judge` | `evaluations/<timestamp>.csv` + `_summary.csv` |
| 4. Browse the results | `uv run eval-viewer` | Streamlit page with pass rates per check; click to see why answers failed |

Useful options:

```bash
uv run eval-answers --limit 5                                # try it out with only 5 generated questions
uv run eval-answers --regenerate-questions                   # new set of questions
uv run eval-answers --clear-answers                          # delete earlier answers first (asks; -y skips the question)
uv run eval-answers --regenerate-questions --clear-answers   # completely fresh round
uv run eval-answers --manual                                 # hand-written questions with known pitfalls
uv run eval-answers --refresh-docs                           # download the latest docs before answering
uv run eval-judge --source manual                            # grade the answers to manual questions
```

![Streamlit Evaluation UI](docs/eval-screenshot.png)

> [!NOTE]
> The judge grades **all** logged answers of the current `AGENT_NAME`, including earlier runs. Use `--clear-answers` to start fresh, or bump `AGENT_NAME` when comparing agent versions. The checklist is in `src/app/evaluation/judge.py`.

**Search quality** is checked by hand, without an LLM:

```bash
uv run eval-search                # hybrid search (default)
uv run eval-search text vector    # compare strategies
uv run eval-search all
uv run eval-search --code         # search the source code instead (prints file, lines and enclosing definition per result)
```

Look at the printed results and judge their relevance. Notes from earlier runs are in the docstring of `src/app/evaluation/search_eval.py`.

## Roadmap

- [ ] Index source code as well as Markdown (for questions such as how fuzzing is implemented)
- [ ] Add a web-search to look things up in the official documentation if something cannot be fully answered
- [ ] Cache the downloaded docs and embeddings between runs

## FAQ / Troubleshooting

**The first start is slow.**
On startup the app downloads the mediasoup repository and the embedding model, then embeds every section. Later questions are fast. The Streamlit app does this once per server process.

**`Failed to download repository: <status>`**
GitHub could not be reached, or the repo or branch name is wrong. Check your connection and the `REPO_*` constants.

**Authentication error from Anthropic**
Run `ant auth status` to see which credentials are in use, and `ant auth login` to sign in again. If an old `ANTHROPIC_API_KEY` is set in your shell, it overrides the CLI login, so unset it.

**Where is my data stored?**
Chats are saved in `conversations/` and interaction logs in `logs/`, both in the current working directory. Both may contain private questions, so both folders are git-ignored. Evaluation questions, answers and judge results are saved in `evaluations/`, separate from chat logs. It's git-ignored too, since a new evaluation run is cheap.

## Contributing

This is a one-off personal course project for learning purposes with little actual use, so outside contributions aren't expected or desired.

## Credits

- [AI Hero course](https://aishippinglabs.com/courses/aihero/) by AI Shipping Labs, which this project is built in (large parts of the code are directly taken from it)
- [mediasoup](https://mediasoup.org) by Versatica, whose documentation this assistant answers questions about
- [pydantic-ai](https://ai.pydantic.dev), [Anthropic Claude](https://www.anthropic.com), [minsearch](https://github.com/alexeygrigorev/minsearch), [sentence-transformers](https://www.sbert.net), [Streamlit](https://streamlit.io)
