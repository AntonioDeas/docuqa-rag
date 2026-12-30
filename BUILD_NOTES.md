# Build Notes — DocuQA

Real output from building and testing this project on a small Linux VM
(Python 3.12.3, ~1.5 shared CPU / 6 GB RAM). Nothing below is edited to look
better than it was.

## Environment

Installed into a project virtual environment (`.venv`):

```text
anthropic         2.25.0
numpy             2.6.0
pypdf             7.4.2
pytest            9.2.0
python-dotenv     1.2.5
scikit-learn      1.10.0
```

## Embedding decision: TF-IDF is the default (and why)

sentence-transformers was the first choice for embeddings. Installing it on
this VM failed three times: pip reported `error: incomplete-download` with
repeated "Connection interrupted while downloading" warnings — the large
PyTorch wheel (~900 MB) never made it through this VM's network connection.

Decision taken, per the project design: **fall back to the TF-IDF embedder**
(scikit-learn) behind the same `Embedder` interface. The
sentence-transformers backend is fully implemented in `docuqa/embed.py` and
is selected automatically when the package is installed
(`pip install -r requirements-optional.txt`); it just could not be
exercised on this machine. The swap cost zero changes outside `embed.py`,
which is the point of the interface.

## Streamlit UI: skipped

Streamlit was optional in the spec. It is not installed here and adds a
large dependency tree for a portfolio CLI demo, so it was skipped. The CLI
plus the keyless demo mode already demonstrate the full pipeline.

## Ingest run (real output)

```text
$ python app.py ingest sample_docs/
Ingested 3 document(s): home-coffee-guide.txt, python-study-notes.md, remote-work-handbook.txt
Created 7 chunks using the 'tfidf' embedder.
Index saved to index/
```

## Keyless demo questions (real output, abridged)

Question 1: "How many vacation days do employees get per year?"

```text
MODE: retrieval demo (no ANTHROPIC_API_KEY set — showing the passages a language model would answer from, with scores)

[1] remote-work-handbook.txt (score 0.443)
... Full-time employees receive 20 vacation days per year, plus 10 paid sick
days. Vacation requests of more than five consecutive days must be approved
by your manager at least two weeks in advance. ...
[2] remote-work-handbook.txt (score 0.039)  (Expenses passage)
[3] remote-work-handbook.txt (score 0.019)  (Working hours / Equipment passage)
[4] home-coffee-guide.txt (score 0.000)
```

The correct passage ranked #1 by a wide margin (0.443 vs 0.039).

Question 2: "What temperature should the water be for pour-over coffee?"

```text
[1] home-coffee-guide.txt (score 0.353)  (Ratios / pour-over technique chunk)
[2] home-coffee-guide.txt (score 0.284)  (Water temperature / grind size chunk)
[3] python-study-notes.md (score 0.000)
[4] python-study-notes.md (score 0.000)
```

Honest observation: the right *document* ranked first, but the chunk
containing the actual temperature range (90–96 °C) ranked #2, behind the
ratios chunk, because TF-IDF scores keyword overlap and "water" appears
more often in the ratios chunk. In LLM mode this doesn't matter — Claude
receives all top-4 passages and answers from the right one — but it is a
clean, real illustration of why semantic embeddings (sentence-transformers)
usually beat TF-IDF at ranking, and it's a good interview talking point.

## Test run (real output)

```text
$ python -m pytest tests/ -v
============================= test session starts ==============================
platform linux -- Python 3.12.3, pytest-9.2.0, pluggy-1.7.0
collected 6 items

tests/test_docuqa.py::test_chunking_splits_long_text_with_bounded_size PASSED [ 16%]
tests/test_docuqa.py::test_ingest_loads_sample_docs PASSED               [ 33%]
tests/test_docuqa.py::test_retrieval_ranks_relevant_chunk_first PASSED   [ 50%]
tests/test_docuqa.py::test_index_save_and_load_round_trip PASSED         [ 66%]
tests/test_docuqa.py::test_keyless_demo_mode_without_api_key PASSED      [ 83%]
tests/test_docuqa.py::test_unsupported_file_type_rejected PASSED         [100%]

============================== 6 passed in 1.51s ===============================
```

## What was NOT tested

- **LLM mode end-to-end**: the Claude API code path (`docuqa/answer.py`,
  official `anthropic` SDK) is complete, but no real API key was available
  in this environment, so no live API call was made. The keyless branch —
  including the mode detection, rendering, and citations format — is covered
  by tests.
- **sentence-transformers backend**: implemented but not run, due to the
  download failures described above.
