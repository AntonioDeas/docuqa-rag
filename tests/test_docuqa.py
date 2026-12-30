"""Tests for DocuQA. All tests run without an API key."""

from pathlib import Path

import pytest

from docuqa import answer_question, chunk_text, get_embedder, ingest_paths
from docuqa.retrieve import VectorIndex

SAMPLE_DOCS = Path(__file__).parent.parent / "sample_docs"


def test_chunking_splits_long_text_with_bounded_size():
    text = "\n\n".join(f"Paragraph {i}. " + ("word " * 60) for i in range(6))
    chunks = chunk_text(text, source="long.txt", max_chars=800, overlap_chars=120)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 800 for c in chunks)
    assert all(c.source == "long.txt" for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_ingest_loads_sample_docs():
    chunks = ingest_paths([SAMPLE_DOCS])
    sources = {c.source for c in chunks}
    assert sources == {
        "remote-work-handbook.txt",
        "python-study-notes.md",
        "home-coffee-guide.txt",
    }
    assert len(chunks) >= 3


def test_retrieval_ranks_relevant_chunk_first(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "pets.txt").write_text(
        "Dogs need daily walks, fresh water, and a consistent feeding schedule."
    )
    (docs / "space.txt").write_text(
        "The Moon orbits the Earth roughly once every 27 days and causes tides."
    )
    chunks = ingest_paths([docs])
    index = VectorIndex.build(chunks, get_embedder(prefer="tfidf"))
    results = index.search("How often does the Moon orbit the Earth?", top_k=1)
    assert len(results) == 1
    assert results[0].chunk.source == "space.txt"
    assert results[0].score > 0


def test_index_save_and_load_round_trip(tmp_path):
    chunks = ingest_paths([SAMPLE_DOCS])
    index = VectorIndex.build(chunks, get_embedder(prefer="tfidf"))
    index.save(tmp_path / "idx")

    loaded = VectorIndex.load(tmp_path / "idx")
    loaded.attach_embedder(tmp_path / "idx")
    results = loaded.search("How many vacation days do employees get?", top_k=1)
    assert results[0].chunk.source == "remote-work-handbook.txt"


def test_keyless_demo_mode_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    chunks = ingest_paths([SAMPLE_DOCS])
    index = VectorIndex.build(chunks, get_embedder(prefer="tfidf"))
    results = index.search("What temperature should coffee water be?", top_k=2)
    answer = answer_question("What temperature should coffee water be?", results)
    assert answer.mode == "retrieval-demo"
    rendered = answer.render()
    assert "retrieval demo" in rendered
    assert "home-coffee-guide.txt" in rendered


def test_unsupported_file_type_rejected(tmp_path):
    bad = tmp_path / "data.xyz"
    bad.write_text("nope")
    with pytest.raises(ValueError):
        ingest_paths([bad])
