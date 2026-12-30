"""A tiny local vector index for DocuQA.

Stores chunk embeddings in a NumPy ``.npz`` file and chunk metadata in JSON —
no database server, no cloud service. Search is cosine similarity (a dot
product, because all vectors are L2-normalised at embed time).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .embed import Embedder, load_embedder

VECTORS_FILE = "vectors.npz"
CHUNKS_FILE = "chunks.json"
EMBEDDER_FILE = "embedder.pkl"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, roughly -1..1 (TF-IDF: 0..1)


class VectorIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        embedder_name: str,
    ) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.embedder_name = embedder_name
        self._embedder: Embedder | None = None

    # -- building ---------------------------------------------------------
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        if not chunks:
            raise ValueError("No chunks to index — did the documents load?")
        texts = [c.text for c in chunks]
        embedder.fit(texts)
        vectors = embedder.encode(texts)
        index = cls(chunks=chunks, vectors=vectors, embedder_name=embedder.name)
        index._embedder = embedder
        return index

    # -- persistence ------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / VECTORS_FILE,
            vectors=self.vectors,
            embedder_name=np.array(self.embedder_name),
        )
        (directory / CHUNKS_FILE).write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2),
            encoding="utf-8",
        )
        if self._embedder is not None:
            self._embedder.save(directory / EMBEDDER_FILE)

    @classmethod
    def load(cls, directory: str | Path) -> "VectorIndex":
        directory = Path(directory)
        if not (directory / VECTORS_FILE).exists():
            raise FileNotFoundError(
                f"No index found in {directory}. Run `python app.py ingest ...` first."
            )
        data = np.load(directory / VECTORS_FILE, allow_pickle=False)
        chunks = [
            Chunk.from_dict(d)
            for d in json.loads((directory / CHUNKS_FILE).read_text(encoding="utf-8"))
        ]
        return cls(
            chunks=chunks,
            vectors=data["vectors"],
            embedder_name=str(data["embedder_name"]),
        )

    # -- querying ---------------------------------------------------------
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            raise RuntimeError(
                "This index was loaded from disk; attach an embedder with "
                "attach_embedder(state_dir) before searching."
            )
        return self._embedder

    def attach_embedder(self, state_dir: str | Path) -> None:
        """Rebuild the embedder that produced this index (needed to encode
        the query with the same backend the documents were embedded with)."""
        self._embedder = load_embedder(
            self.embedder_name, Path(state_dir) / EMBEDDER_FILE
        )

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        query_vec = self.embedder.encode([query])[0]
        scores = self.vectors @ query_vec  # cosine similarity (normalised vecs)
        order = np.argsort(-scores)[:top_k]
        return [
            SearchResult(chunk=self.chunks[i], score=float(scores[i])) for i in order
        ]
