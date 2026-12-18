"""A folder of files that are slow to create, so they are created once and reused across runs.

Used for the downloaded documentation and its embeddings. Each entry is one file
named by its key; deleting the folder (or a file in it) simply rebuilds it on the
next run.
"""

import io
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

# Relative to where the commands are run, like ``logs/`` and ``evaluations/``.
CACHE_DIR = Path(".cache")


class Cache:
    """Files on disk created once by a callback and read back on later calls.

    Args:
        directory: Folder for the cached files. Defaults to ``CACHE_DIR``,
            looked up when the cache is created (so tests can redirect it).
    """

    def __init__(self, directory: Path | None = None):
        self.directory = Path(directory) if directory is not None else CACHE_DIR

    def path(self, key: str) -> Path:
        """The file that holds the entry ``key``."""
        return self.directory / key

    def get_or_create(self, key: str, create: Callable[[], bytes], refresh: bool = False) -> bytes:
        """Return the cached bytes for ``key``, or call ``create`` and store its result first.

        ``create`` runs only if the entry is missing or ``refresh`` is set. On
        ``refresh`` the old entry is kept until ``create`` has succeeded, so a
        failed download doesn't destroy a working cache.
        """
        path = self.path(key)
        if path.exists() and not refresh:
            return path.read_bytes()

        data = create()
        self._write_atomically(path, data)
        return data

    def get_or_create_array(self, key: str, create: Callable[[], np.ndarray], refresh: bool = False) -> np.ndarray:
        """Like ``get_or_create``, for a numpy array (stored in ``.npy`` format)."""

        def create_npy() -> bytes:
            buffer = io.BytesIO()
            np.save(buffer, create(), allow_pickle=False)
            return buffer.getvalue()

        return np.load(io.BytesIO(self.get_or_create(key, create_npy, refresh)), allow_pickle=False)

    def _write_atomically(self, path: Path, data: bytes) -> None:
        """Write to a temporary file first, so an interrupted run never leaves a half-written entry."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f_out:
                f_out.write(data)
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
