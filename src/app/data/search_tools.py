"""
Text, vector and hybrid search over repository documentation chunks.

Each chunk is a dict with at least a ``section`` key holding the text to
search. Any other keys (title, url, ...) are carried through to the results.
"""

import hashlib
from functools import cached_property

import numpy as np
from minsearch import Index, VectorSearch  # adjust to your actual imports

from app.data.cache import Cache

# The sentence transformer to be used
MODEL_NAME = "sentence-transformers/multi-qa-mpnet-base-cos-v1"


def load_embedding_model(model_name: str):
    """Load a sentence-transformers model.

    The library is imported here instead of at the top of the module: importing it
    (and PyTorch) takes seconds, which would slow down every program that imports
    this module, even when it never searches by meaning.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class RepositorySearch:
    """Search interface over a list of documentation chunks.

    Args:
        chunks: List of dicts, each containing a "section" text field.
        model_name: Name of the sentence-transformers model used for
            vector search. Defaults to ``MODEL_NAME``.
        cache: If given, the chunk embeddings are stored there and reused by
            later runs with the same model and chunks.
        vectorizer_params: Extra options for the keyword index's scikit-learn
            ``TfidfVectorizer``, e.g. a ``preprocessor`` for source code.

    Attributes:
        chunks: The chunks passed at construction time.
        model_name: Name of the sentence-transformers model used
        text_index: Keyword index over the ``"section"`` field.
    """

    chunks: list[dict]
    model_name: str
    text_index: Index

    def __init__(self, chunks, model_name=MODEL_NAME, cache: Cache | None = None, vectorizer_params=None):
        self.chunks = chunks
        self.model_name = model_name
        self.cache = cache
        self._build_text_index(vectorizer_params)

    # ----- Setup -----

    def _build_text_index(self, vectorizer_params=None):
        """Build the keyword index over the ``section`` field."""
        self.text_index = Index(text_fields=["section"], keyword_fields=[], vectorizer_params=vectorizer_params)
        self.text_index.fit(self.chunks)

    @cached_property
    def embedding_model(self):
        """Load the embedding model on first access, then reuse it."""
        return load_embedding_model(self.model_name)

    @property
    def embeddings_cache_key(self):
        """Cache file name for the embeddings of exactly these chunks with this model.

        Any change to the model or a chunk's text gives a new key, so stale
        embeddings are never reused.
        """
        digest = hashlib.sha256(self.model_name.encode())
        for chunk in self.chunks:
            digest.update(b"\0" + chunk["section"].encode())
        return f"embeddings-{digest.hexdigest()[:16]}.npy"

    def _embed_chunks(self):
        return np.array(
            [
                self.embedding_model.encode(chunk["section"])
                for chunk in self.chunks
            ]
        )

    @cached_property
    def vector_index(self):
        """Embed all chunks and build the vector index on first access.

        This is the slowest step (one model call per chunk), so it only
        runs once, when the first vector or hybrid search is made. With a
        cache, the embeddings of an earlier run are loaded instead.
        """
        if self.cache is None:
            embeddings = self._embed_chunks()
        else:
            embeddings = self.cache.get_or_create_array(self.embeddings_cache_key, self._embed_chunks)
        index = VectorSearch()
        index.fit(embeddings, self.chunks)
        return index

    # ----- Public API -----

    def text_search(self, query):
        """Keyword search.

        Args:
            query: Search string.

        Returns:
            List of matching chunks, best match first.
        """
        return self.text_index.search(query)

    def vector_search(self, query):
        """Semantic (embedding-based) search.

        The first call is slow because it loads the model and embeds all
        chunks; later calls are fast.

        Args:
            query: Search string.

        Returns:
            List of matching chunks, most similar first.
        """
        v_query = self.embedding_model.encode(query)
        return self.vector_index.search(v_query)

    def hybrid_search(self, query, prefix_len=100):
        """Combine text and vector results, removing near-duplicates.

        Text results come first, then vector results. Two results count as
        duplicates if the first ``prefix_len`` characters of their
        ``"section"`` match after normalizing whitespace and case.

        Args:
            query: Search string.
            prefix_len: Number of leading characters used to detect
                duplicates. Defaults to 100.

        Returns:
            Deduplicated list of chunks.
        """
        results = self.text_search(query) + self.vector_search(query)

        combined, seen = [], set()
        for result in results:
            # Normalize whitespace and case so trivial differences
            # don't defeat the check.
            key = " ".join(result["section"].split())[:prefix_len].lower()
            if key not in seen:
                seen.add(key)
                combined.append(result)
        return combined