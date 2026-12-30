"""Embedding backends for DocuQA.

Everything in the project talks to the small ``Embedder`` interface below, so
the embedding model can be swapped without touching ingest/retrieve/answer.

Two backends ship with the project:

* ``SentenceTransformerEmbedder`` — semantic embeddings from
  ``all-MiniLM-L6-v2``. Used automatically when the optional
  ``sentence-transformers`` package is installed (see
  ``requirements-optional.txt``).
* ``TfidfEmbedder`` — classic TF-IDF vectors from scikit-learn. Always
  available with the core requirements, needs no model download, and is what
  the keyless demo uses out of the box. TF-IDF matches on keywords rather
  than meaning, so semantic search quality is lower — the interface is the
  same, which is exactly why the swap is a one-line change.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol

import numpy as np

_MAX_TFIDF_FEATURES = 20_000


class Embedder(Protocol):
    """Anything that can turn texts into L2-normalised vectors."""

    name: str

    def fit(self, texts: list[str]) -> None:
        """Learn anything corpus-specific (no-op for pretrained models)."""
        ...

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n_texts, dim) float32 array of normalised vectors."""
        ...

    def save(self, path: Path) -> None:
        """Persist backend state needed at query time (may be a no-op)."""
        ...

    @classmethod
    def load(cls, path: Path) -> "Embedder":
        ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class TfidfEmbedder:
    """TF-IDF vectors via scikit-learn (keyword-based retrieval)."""

    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            max_features=_MAX_TFIDF_FEATURES,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        self._vectorizer.fit(texts)
        self._fitted = True

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder.encode called before fit()")
        return _normalise(self._vectorizer.transform(texts).toarray())

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self._vectorizer, fh)

    @classmethod
    def load(cls, path: Path) -> "TfidfEmbedder":
        obj = cls.__new__(cls)
        with open(path, "rb") as fh:
            obj._vectorizer = pickle.load(fh)
        obj._fitted = True
        return obj


class SentenceTransformerEmbedder:
    """Semantic embeddings via sentence-transformers (all-MiniLM-L6-v2)."""

    name = "sentence-transformers"
    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.MODEL_NAME)

    def fit(self, texts: list[str]) -> None:  # pretrained: nothing to learn
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, convert_to_numpy=True)
        return _normalise(np.asarray(vectors))

    def save(self, path: Path) -> None:  # model is re-downloaded/loaded by name
        return None

    @classmethod
    def load(cls, path: Path) -> "SentenceTransformerEmbedder":
        return cls()


_BACKENDS = {
    TfidfEmbedder.name: TfidfEmbedder,
    SentenceTransformerEmbedder.name: SentenceTransformerEmbedder,
}


def sentence_transformers_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except Exception:
        return False


def get_embedder(prefer: str | None = None) -> Embedder:
    """Pick an embedding backend.

    Uses sentence-transformers when it is installed (better semantic
    retrieval); otherwise falls back to TF-IDF so the project always runs.
    ``prefer`` (or the DOCUQA_EMBEDDER env var) can force a backend.
    """
    import os

    choice = (prefer or os.environ.get("DOCUQA_EMBEDDER") or "auto").lower()
    if choice == "tfidf":
        return TfidfEmbedder()
    if choice in {"sentence-transformers", "st"}:
        return SentenceTransformerEmbedder()
    if choice == "auto":
        if sentence_transformers_available():
            return SentenceTransformerEmbedder()
        return TfidfEmbedder()
    raise ValueError(f"Unknown embedder: {choice!r}")


def load_embedder(name: str, state_path: Path) -> Embedder:
    """Rebuild the embedder that produced an existing index."""
    cls = _BACKENDS[name]
    return cls.load(state_path)
