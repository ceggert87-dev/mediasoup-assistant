"""Tests for ``app.data.cache``.

Every test writes to the temporary ``cache_dir`` from ``tests/conftest.py``.

Tests are grouped in one class per method under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

import numpy as np
import pytest

from app.data.cache import Cache


class CountingFactory:
    """A ``create`` callback that returns ``value`` and counts its calls."""

    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.value


def _fail():
    raise RuntimeError("download failed")


@pytest.fixture
def cache(cache_dir) -> Cache:
    return Cache(cache_dir)


class TestGetOrCreate:
    def test_missing_entry_creates_and_stores_it(self, cache):
        create = CountingFactory(b"zip")

        assert cache.get_or_create("docs.zip", create) == b"zip"
        assert create.calls == 1
        assert cache.path("docs.zip").read_bytes() == b"zip"

    def test_cached_entry_returns_it_without_creating(self, cache):
        cache.get_or_create("docs.zip", CountingFactory(b"old"))
        create = CountingFactory(b"new")

        assert cache.get_or_create("docs.zip", create) == b"old"
        assert create.calls == 0

    def test_refresh_creates_again_and_replaces_entry(self, cache):
        cache.get_or_create("docs.zip", CountingFactory(b"old"))

        assert cache.get_or_create("docs.zip", CountingFactory(b"new"), refresh=True) == b"new"
        assert cache.path("docs.zip").read_bytes() == b"new"

    def test_failed_refresh_keeps_old_entry_and_no_temp_files(self, cache, cache_dir):
        cache.get_or_create("docs.zip", CountingFactory(b"old"))

        with pytest.raises(RuntimeError):
            cache.get_or_create("docs.zip", _fail, refresh=True)

        assert cache.path("docs.zip").read_bytes() == b"old"
        assert [path.name for path in cache_dir.iterdir()] == ["docs.zip"]


class TestGetOrCreateArray:
    def test_cached_array_returns_equal_array_without_creating(self, cache):
        original = np.arange(6, dtype=np.float32).reshape(2, 3)
        cache.get_or_create_array("embeddings.npy", CountingFactory(original))
        create = CountingFactory(np.zeros(1))

        loaded = cache.get_or_create_array("embeddings.npy", create)

        np.testing.assert_array_equal(loaded, original)
        assert loaded.dtype == original.dtype
        assert create.calls == 0
