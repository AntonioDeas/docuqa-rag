"""Document loading for DocuQA.

Reads .txt / .md / .pdf files (or whole directories of them) and turns them
into Chunk objects ready for embedding.
"""

from __future__ import annotations

from pathlib import Path

from .chunking import Chunk, chunk_text

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def load_text(path: Path) -> str:
    """Extract plain text from a single supported file."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError(f"Unsupported file type: {path.suffix} ({path})")


def collect_files(paths: list[str | Path]) -> list[Path]:
    """Expand files/directories into a flat list of supported documents."""
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(
                sorted(
                    p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES
                )
            )
        elif path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(path)
        elif path.is_file():
            raise ValueError(f"Unsupported file type: {path.suffix} ({path})")
        else:
            raise FileNotFoundError(f"No such file or directory: {path}")
    return files


def ingest_paths(paths: list[str | Path]) -> list[Chunk]:
    """Load and chunk every document found under ``paths``."""
    chunks: list[Chunk] = []
    for file in collect_files(paths):
        text = load_text(file)
        chunks.extend(chunk_text(text, source=file.name))
    return chunks
