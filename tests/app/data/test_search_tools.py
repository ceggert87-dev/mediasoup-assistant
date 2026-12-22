"""Tests for ``app.data.search_tools``.

The Hugging Face embedding model is never downloaded: ``load_embedding_model`` is
replaced by ``FakeEmbedder`` for every test in this file. Cached embeddings go
to the temporary ``cache_dir`` from ``tests/conftest.py``. Ranking quality with
the real model is checked by hand with ``uv run eval-search``, so these tests
only cover this module's own logic: when the model is loaded, and how hybrid
search merges results.

Tests are grouped in one class per class under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

from typing import ClassVar

import numpy as np
import pytest

from app.data import search_tools
from app.data.cache import Cache
from app.data.search_tools import RepositorySearch


class FakeEmbedder:
    """Stands in for ``SentenceTransformer``: every text gets the same vector, so every chunk matches."""

    instances: ClassVar[list[FakeEmbedder]] = []

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.encoded_texts: list[str] = []
        FakeEmbedder.instances.append(self)

    def encode(self, text: str) -> np.ndarray:
        self.encoded_texts.append(text)
        return np.ones(3)


@pytest.fixture(autouse=True)
def fake_embedding_model(monkeypatch):
    """Applied to every test here: no test can download the real model."""
    FakeEmbedder.instances = []
    monkeypatch.setattr(search_tools, "load_embedding_model", FakeEmbedder)


RUST = {"filename": "rust/README.md", "section": "## Rust\n\nRun the rust tests with cargo test."}
NODE = {"filename": "CHANGELOG.md", "section": "### 3.14.0\n\nRequire Node >= 20, drop Node 18."}
RTCP = {"filename": "doc/RTCP.md", "section": "## RTCP\n\nList of implemented RTCP packet types."}
CHUNKS = [RUST, NODE, RTCP]

# Passed where the query doesn't matter, because the searches are replaced by fixed results.
ANY_QUERY = "any query"


def _chunk(section: str) -> dict:
    return {"filename": "x.md", "section": section}


@pytest.fixture
def search() -> RepositorySearch:
    return RepositorySearch(CHUNKS)


@pytest.fixture
def search_with_fixed_results(search, monkeypatch):
    """A search whose text_search and vector_search ignore the query and return fixed lists."""

    def _make_search(text: list[dict], vector: list[dict]) -> RepositorySearch:
        monkeypatch.setattr(search, "text_search", lambda query: text)
        monkeypatch.setattr(search, "vector_search", lambda query: vector)
        return search

    return _make_search


class TestRepositorySearch:
    # ----- Loading the embedding model only when needed -----

    def test_new_search_does_not_load_embedding_model(self, search):
        assert FakeEmbedder.instances == []

    def test_text_search_does_not_load_embedding_model(self, search):
        search.text_search("cargo")

        assert FakeEmbedder.instances == []

    def test_first_vector_search_loads_configured_model(self):
        search = RepositorySearch(CHUNKS, model_name="some/model")

        search.vector_search("rust")

        [model] = FakeEmbedder.instances
        assert model.model_name == "some/model"

    def test_repeated_vector_searches_embed_chunks_only_once(self, search):
        search.vector_search("rust")
        search.vector_search("node")

        [model] = FakeEmbedder.instances
        chunk_texts = [chunk["section"] for chunk in CHUNKS]
        assert sorted(model.encoded_texts) == sorted([*chunk_texts, "rust", "node"])

    # ----- Caching the chunk embeddings -----

    def test_cached_embeddings_are_reused_by_new_search(self, cache_dir):
        RepositorySearch(CHUNKS, cache=Cache(cache_dir)).vector_search("rust")
        FakeEmbedder.instances = []

        RepositorySearch(CHUNKS, cache=Cache(cache_dir)).vector_search("node")

        [model] = FakeEmbedder.instances
        assert model.encoded_texts == ["node"]  # only the query, no chunk

    @pytest.mark.parametrize(
        ("chunks", "model_name"),
        [
            ([RUST, NODE, {**RTCP, "section": "changed text"}], search_tools.MODEL_NAME),
            (CHUNKS, "other/model"),
        ],
        ids=["changed_chunk", "other_model"],
    )
    def test_changed_chunks_or_model_embed_chunks_again(self, cache_dir, chunks, model_name):
        RepositorySearch(CHUNKS, cache=Cache(cache_dir)).vector_search("rust")
        FakeEmbedder.instances = []

        RepositorySearch(chunks, model_name=model_name, cache=Cache(cache_dir)).vector_search("rust")

        [model] = FakeEmbedder.instances
        assert sorted(model.encoded_texts) == sorted([*(c["section"] for c in chunks), "rust"])

    # ----- hybrid_search: merging rules -----
    # These tests replace text_search and vector_search with fixed results, so they
    # check only how hybrid_search combines the two lists. The query is ignored.

    def test_hybrid_search_returns_text_results_before_vector_results(self, search_with_fixed_results):
        text_hit, vector_hit = _chunk("from text search"), _chunk("from vector search")
        search = search_with_fixed_results(text=[text_hit], vector=[vector_hit])

        assert search.hybrid_search(ANY_QUERY) == [text_hit, vector_hit]

    def test_hybrid_search_chunk_found_by_both_returns_it_once(self, search_with_fixed_results):
        search = search_with_fixed_results(text=[RUST, NODE], vector=[RUST, RTCP])

        assert search.hybrid_search(ANY_QUERY) == [RUST, NODE, RTCP]

    def test_hybrid_search_whitespace_and_case_differences_count_as_duplicates(self, search_with_fixed_results):
        original = _chunk("## Rust\n\nRun the tests.")
        reformatted = _chunk("## rust   Run THE tests.")
        search = search_with_fixed_results(text=[original], vector=[reformatted])

        assert search.hybrid_search(ANY_QUERY) == [original]

    def test_hybrid_search_difference_after_prefix_counts_as_duplicate(self, search_with_fixed_results):
        first, second = _chunk("same start a"), _chunk("same start b")
        search = search_with_fixed_results(text=[first], vector=[second])

        assert search.hybrid_search(ANY_QUERY, prefix_len=len("same start ")) == [first]

    def test_hybrid_search_difference_within_prefix_keeps_both(self, search_with_fixed_results):
        first, second = _chunk("alpha text"), _chunk("beta text")
        search = search_with_fixed_results(text=[first], vector=[second])

        assert search.hybrid_search(ANY_QUERY) == [first, second]

    # ----- hybrid_search: end to end -----

    def test_hybrid_search_with_real_indexes_returns_each_chunk_once(self, search):
        # The fake embedder matches every chunk, and text search also finds RUST.
        results = search.hybrid_search("cargo")

        assert sorted(r["filename"] for r in results) == sorted(c["filename"] for c in CHUNKS)
