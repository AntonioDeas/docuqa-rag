"""Text chunking utilities for DocuQA.

Splits raw document text into overlapping chunks that are small enough to
embed and retrieve precisely, while keeping enough context in each chunk for
the language model to answer from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    """One retrievable passage of a document."""

    text: str
    source: str  # file name the chunk came from
    index: int  # position of the chunk within its source document

    def to_dict(self) -> dict:
        return {"text": self.text, "source": self.source, "index": self.index}

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(text=data["text"], source=data["source"], index=data["index"])


def _split_paragraphs(text: str) -> list[str]:
    """Split on blank lines, falling back to single newlines / sentences."""
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in text.splitlines() if p.strip()]
    return parts


def chunk_text(
    text: str,
    source: str,
    max_chars: int = 800,
    overlap_chars: int = 120,
) -> list[Chunk]:
    """Split ``text`` into overlapping chunks of at most ``max_chars``.

    Paragraphs are kept together where possible; a paragraph longer than
    ``max_chars`` is hard-split with a small character overlap so ideas that
    straddle a boundary still appear whole in at least one chunk.
    """
    chunks: list[Chunk] = []
    buffer = ""

    def flush(buf: str) -> None:
        if buf.strip():
            chunks.append(Chunk(text=buf.strip(), source=source, index=len(chunks)))

    for para in _split_paragraphs(text):
        if len(para) > max_chars:
            flush(buffer)
            buffer = ""
            start = 0
            while start < len(para):
                piece = para[start : start + max_chars]
                chunks.append(
                    Chunk(text=piece.strip(), source=source, index=len(chunks))
                )
                if start + max_chars >= len(para):
                    break
                start += max_chars - overlap_chars
        elif len(buffer) + len(para) + 1 <= max_chars:
            buffer = f"{buffer}\n{para}" if buffer else para
        else:
            flush(buffer)
            buffer = para
    flush(buffer)
    return chunks
