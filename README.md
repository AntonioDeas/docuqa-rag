# DocuQA — RAG Document Assistant

Ask questions about your own documents and get answers grounded in what the
documents actually say — with citations.

DocuQA is a small, dependency-light **retrieval-augmented generation (RAG)**
application written in Python. You point it at PDF or text documents, it
builds a searchable vector index, and when you ask a question it retrieves
the most relevant passages and (optionally) has the Claude API answer from
those passages only, citing its sources.

## Why RAG?

A language model on its own doesn't know anything about *your* documents,
and it will happily make things up. RAG fixes that:

1. **Ingest** — documents are split into small overlapping chunks.
2. **Embed** — each chunk is turned into a vector (a list of numbers that
   represents its content).
3. **Retrieve** — a question is embedded the same way, and the chunks whose
   vectors are closest (cosine similarity) are pulled out.
4. **Generate** — the retrieved passages are given to the LLM as context,
   with instructions to answer only from them and cite sources.

## Two ways to run it

| Mode | Needs | What you get |
| --- | --- | --- |
| **Retrieval demo mode** (default) | Nothing — no API key | The top retrieved passages with similarity scores. Shows the retrieval half of RAG working, free. |
| **LLM mode** | `ANTHROPIC_API_KEY` | A written answer from Claude, grounded in the retrieved passages, with `[1]`, `[2]` citations. |

## Quick start

```bash
git clone <this repo>
cd docuqa-rag
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Build the index from the bundled sample documents
python app.py ingest sample_docs/

# Ask questions (keyless demo mode)
python app.py ask "How many vacation days do employees get per year?"
python app.py ask "What temperature should the water be for pour-over coffee?"
```

To enable generated answers, copy `.env.example` to `.env`, add your
Anthropic API key, and ask again — same commands, now with real answers.

Ingest your own documents the same way:

```bash
python app.py ingest path/to/handbook.pdf path/to/notes/
python app.py ask "What does the handbook say about expenses?"
```

## Example output (keyless demo mode)

```text
$ python app.py ask "How many vacation days do employees get per year?"

MODE: retrieval demo (no ANTHROPIC_API_KEY set — showing the passages a
language model would answer from, with scores)

[1] remote-work-handbook.txt (score 0.443)
...
Full-time employees receive 20 vacation days per year, plus 10 paid sick
days. Vacation requests of more than five consecutive days must be approved
by your manager at least two weeks in advance. ...
```

With an API key, the same question returns a written answer such as
"Employees receive 20 vacation days per year, plus 10 paid sick days [1]."
followed by the source list.

## Project structure

```text
app.py               CLI entry point (ingest / ask commands)
docuqa/
  chunking.py        Splits documents into overlapping chunks
  ingest.py          Loads .txt / .md / .pdf files (pypdf for PDFs)
  embed.py           Embedding backends behind one interface
  retrieve.py        NumPy vector index: save, load, cosine-similarity search
  answer.py          Claude API answering with citations + keyless demo mode
sample_docs/         Three small sample documents so the demo works instantly
tests/               pytest suite — all tests run without an API key
```

## Embedding backends

Everything talks to one small `Embedder` interface, so the embedding model
can be swapped without touching the rest of the code:

- **TF-IDF (default, always available)** — scikit-learn TF-IDF vectors.
  No downloads, runs anywhere. It matches on *keywords*, not meaning.
- **sentence-transformers (optional)** — semantic embeddings from
  `all-MiniLM-L6-v2`. Install with
  `pip install -r requirements-optional.txt` and DocuQA uses it
  automatically (or force a backend with the `DOCUQA_EMBEDDER` env var).
  Understands that "time off" and "vacation days" are related; TF-IDF
  mostly doesn't.

The vector store is deliberately simple: a NumPy `.npz` file plus a JSON
file of chunk metadata on local disk. No database service, no cloud.

## Tests

```bash
python -m pytest tests/ -v
```

Six tests cover chunking, ingestion, retrieval ranking, index
save/load round-trip, keyless demo mode, and error handling — all without
an API key.

## Skills demonstrated

Python · RAG architecture · LLM API integration (Anthropic Claude SDK) ·
embeddings & vector search (NumPy, cosine similarity) · TF-IDF /
scikit-learn · PDF text extraction (pypdf) · CLI design (argparse) ·
pytest · virtual environments & dependency management · designing for
graceful degradation (keyless mode) · clean package structure with a
swappable interface

## Possible next steps

- Swap the NumPy index for a dedicated vector database (FAISS, Chroma)
- Add a Streamlit web UI
- Support more file types (DOCX, HTML) and larger corpora with batched embedding
- Add re-ranking and answer evaluation
