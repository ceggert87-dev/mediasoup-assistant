"""Tests for ``app.data.data_loader``.

Downloads are faked with an in-memory zip, except for one ``network`` test that
fetches the real mediasoup docs. Cached zips go to the temporary ``cache_dir``
from ``tests/conftest.py``.

Tests are grouped in one class per function under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

import io
import zipfile

import pytest

from app.data import data_loader
from app.data.cache import Cache
from app.data.data_loader import (
    _split_markdown_by_level,
    download_repo_zip,
    fetch_documentation_chunks,
    read_repo_files,
)


class FakeResponse:
    def __init__(self, status_code: int, content: bytes = b""):
        self.status_code = status_code
        self.content = content


def _zip_of(files: dict[str, bytes]) -> bytes:
    """Build an in-memory zip like GitHub's, with every file under a ``repo-branch/`` folder."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, data in files.items():
            zf.writestr(f"repo-main/{name}", data)
    return buffer.getvalue()


@pytest.fixture
def fake_download(monkeypatch):
    """Replace the GitHub download with a zip of the given files; returns the list of requested URLs."""

    def _install(files: dict[str, bytes] | None = None, status_code: int = 200) -> list[str]:
        response = FakeResponse(status_code, _zip_of(files or {}))
        requested_urls: list[str] = []

        def fake_get(url):
            requested_urls.append(url)
            return response

        monkeypatch.setattr(data_loader.requests, "get", fake_get)
        return requested_urls

    return _install


@pytest.fixture
def cache(cache_dir) -> Cache:
    return Cache(cache_dir)


def _first_lines(sections: list[str]) -> list[str]:
    return [section.splitlines()[0] for section in sections]


class TestDownloadRepoZip:
    def test_cached_zip_is_not_downloaded_again(self, fake_download, cache):
        requested_urls = fake_download({"a.md": b"A"})

        first = download_repo_zip("owner", "repo", "main", cache=cache)
        second = download_repo_zip("owner", "repo", "main", cache=cache)

        assert first == second
        assert requested_urls == ["https://codeload.github.com/owner/repo/zip/refs/heads/main"]

    def test_different_branches_are_cached_separately(self, fake_download, cache):
        requested_urls = fake_download({"a.md": b"A"})

        download_repo_zip("owner", "repo", "main", cache=cache)
        download_repo_zip("owner", "repo", "v3", cache=cache)

        assert len(requested_urls) == 2


class TestReadRepoFiles:
    def test_include_selects_files_by_path_without_zip_folder(self, fake_download):
        fake_download({"src/a.cpp": b"int a;", "src/b.py": b"b = 1", "test/c.cpp": b"int c;"})

        files = read_repo_files("owner", "repo", "main", include=lambda path: path.startswith("src/") and path.endswith(".cpp"))

        assert files == {"src/a.cpp": "int a;"}


class TestFetchDocumentationChunks:
    def test_markdown_file_returns_one_chunk_per_section(self, fake_download):
        fake_download({"guide.md": b"### Install\nRun npm.\n\n### Usage\nCall it."})

        chunks = fetch_documentation_chunks("owner", "repo", "main")

        assert [chunk["filename"] for chunk in chunks] == ["guide.md"] * 2
        assert _first_lines([chunk["section"] for chunk in chunks]) == ["### Install", "### Usage"]

    def test_frontmatter_is_copied_to_each_chunk_and_not_searched(self, fake_download):
        fake_download({"page.md": b"---\ntitle: Intro\n---\n### A\nText a.\n\n### B\nText b."})

        chunks = fetch_documentation_chunks("owner", "repo", "main")

        assert [chunk["title"] for chunk in chunks] == ["Intro", "Intro"]
        assert all("title:" not in chunk["section"] for chunk in chunks)

    def test_only_markdown_files_become_chunks(self, fake_download):
        fake_download({"a.md": b"A", "b.mdx": b"B", "C.MD": b"C", "main.py": b"print()", "notes.txt": b"N"})

        chunks = fetch_documentation_chunks("owner", "repo", "main")

        assert sorted(chunk["filename"] for chunk in chunks) == ["C.MD", "a.md", "b.mdx"]

    def test_filename_is_path_in_repo_without_zip_folder(self, fake_download):
        fake_download({"doc/RTCP.md": b"### NACK\nSupported."})

        chunks = fetch_documentation_chunks("owner", "repo", "main")

        assert [chunk["filename"] for chunk in chunks] == ["doc/RTCP.md"]

    def test_failed_download_raises_error_with_status_code(self, fake_download):
        fake_download(status_code=404)

        with pytest.raises(Exception, match="404"):
            fetch_documentation_chunks("owner", "missing-repo", "main")

    @pytest.mark.network
    def test_mediasoup_repo_returns_markdown_chunks(self):
        chunks = fetch_documentation_chunks("versatica", "mediasoup", "v3")

        assert chunks, "expected at least one documentation chunk"
        assert all(chunk["filename"].lower().endswith((".md", ".mdx")) for chunk in chunks)
        assert all(chunk["section"].strip() for chunk in chunks), "no chunk should be empty"
        assert any(chunk["filename"].endswith("README.md") for chunk in chunks)


MARKDOWN_SAMPLES = {
    "level_3_headers": "### First\nAlpha text.\n\n### Second\nBeta text.\n",
    "level_2_headers_only": "## First\nAlpha text.\n\n## Second\nBeta text.\n",
    "level_1_headers_only": "# Title\nAlpha text.\n\n# Other\nBeta text.\n",
    "no_headers": "Just a paragraph.\n\nAnd another one.\n",
    "mixed_levels": "# Title\nIntro.\n\n## Part\nPart text.\n\n### Detail\nDetail text.\n\n#### Deeper\nDeep text.\n",
    "preamble_before_first_header": "Some intro text.\n\n### First\nAlpha text.\n",
    "header_without_content": "### Empty\n### Filled\nSome text.\n",
    "hash_without_space_is_not_a_header": "###NotAHeader\nText.\n\n### Real\nMore text.\n",
    "header_inside_code_block": "### Setup\n```bash\n### not a real header\necho hi\n```\n",
}

all_samples = pytest.mark.parametrize(
    "markdown", MARKDOWN_SAMPLES.values(), ids=MARKDOWN_SAMPLES.keys()
)


def _without_whitespace(text: str) -> str:
    """Drop all whitespace, so only the actual content is compared."""
    return "".join(text.split())


class TestSplitMarkdownByLevel:
    # ----- No content is lost -----

    @all_samples
    def test_any_markdown_keeps_all_content(self, markdown):
        sections = _split_markdown_by_level(markdown, level=3)

        assert _without_whitespace("".join(sections)) == _without_whitespace(markdown)

    @all_samples
    def test_any_markdown_returns_no_empty_sections(self, markdown):
        sections = _split_markdown_by_level(markdown, level=3)

        assert all(section.strip() for section in sections)

    # ----- Where the cuts are made -----

    def test_level_3_headers_starts_one_section_per_header(self):
        sections = _split_markdown_by_level(MARKDOWN_SAMPLES["level_3_headers"], level=3)

        assert _first_lines(sections) == ["### First", "### Second"]

    def test_only_level_2_headers_falls_back_to_level_2(self):
        sections = _split_markdown_by_level(MARKDOWN_SAMPLES["level_2_headers_only"], level=3)

        assert _first_lines(sections) == ["## First", "## Second"]

    def test_text_before_first_header_returns_it_as_own_section(self):
        sections = _split_markdown_by_level(MARKDOWN_SAMPLES["preamble_before_first_header"], level=3)

        assert _first_lines(sections) == ["Some intro text.", "### First"]

    def test_no_headers_returns_one_section(self):
        assert len(_split_markdown_by_level(MARKDOWN_SAMPLES["no_headers"], level=3)) == 1

    @pytest.mark.parametrize("markdown", ["", "   \n\n  "], ids=["empty", "whitespace_only"])
    def test_empty_text_returns_no_sections(self, markdown):
        assert _split_markdown_by_level(markdown, level=3) == []
