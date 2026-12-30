#!/usr/bin/env python3
"""DocuQA command-line interface.

Usage:
    python app.py ingest sample_docs/                 # build the index
    python app.py ingest handbook.pdf notes.txt       # ...or specific files
    python app.py ask "How many vacation days do I get?"
    python app.py ask "What temperature should the water be?" --top-k 3

Set ANTHROPIC_API_KEY (see .env.example) for generated answers with
citations. Without a key, `ask` runs in retrieval demo mode and prints the
top passages with similarity scores.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from docuqa import answer_question, get_embedder, ingest_paths
from docuqa.retrieve import VectorIndex

DEFAULT_INDEX_DIR = Path("index")


def cmd_ingest(args: argparse.Namespace) -> int:
    chunks = ingest_paths(args.paths)
    embedder = get_embedder()
    index = VectorIndex.build(chunks, embedder)
    index.save(args.index)
    sources = sorted({c.source for c in chunks})
    print(f"Ingested {len(sources)} document(s): {', '.join(sources)}")
    print(f"Created {len(chunks)} chunks using the '{embedder.name}' embedder.")
    print(f"Index saved to {args.index}/")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    index = VectorIndex.load(args.index)
    index.attach_embedder(args.index)
    results = index.search(args.question, top_k=args.top_k)
    if not results:
        print("No passages found. Ingest some documents first.")
        return 1
    answer = answer_question(args.question, results)
    print(answer.render())
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    parser = argparse.ArgumentParser(
        prog="docuqa", description="DocuQA — RAG document assistant"
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="index directory (default: ./index)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="ingest documents and build the index")
    p_ingest.add_argument("paths", nargs="+", help="files or directories to ingest")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="ask a question against the index")
    p_ask.add_argument("question", help="the question, in quotes")
    p_ask.add_argument("--top-k", type=int, default=4, help="passages to retrieve")
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
