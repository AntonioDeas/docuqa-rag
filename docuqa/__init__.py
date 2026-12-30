"""DocuQA — a small retrieval-augmented generation (RAG) document assistant."""

from .answer import Answer, answer_question
from .chunking import Chunk, chunk_text
from .embed import get_embedder
from .ingest import ingest_paths
from .retrieve import SearchResult, VectorIndex

__all__ = [
    "Answer",
    "Chunk",
    "SearchResult",
    "VectorIndex",
    "answer_question",
    "chunk_text",
    "get_embedder",
    "ingest_paths",
]

__version__ = "1.0.0"
