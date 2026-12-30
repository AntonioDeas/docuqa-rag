# Interview Walkthrough — DocuQA

A one-page, plain-language guide to explaining this project in an interview.

## What RAG is (say it like this)

"A normal chatbot only knows what it learned in training, so it can't answer
questions about your own documents — and it might make things up. RAG stands
for retrieval-augmented generation. Before the AI answers, the system first
*retrieves* the relevant pages from your documents and hands them to the AI
as context. The AI then answers from those pages and cites them. Retrieval
first, generation second."

## What each file does

| File | Job |
| --- | --- |
| `docuqa/chunking.py` | Splits documents into small overlapping chunks (~800 characters). Small chunks retrieve precisely; overlap stops ideas being cut in half. |
| `docuqa/ingest.py` | Reads `.txt`, `.md`, and `.pdf` files (pypdf extracts PDF text) and turns them into chunks. |
| `docuqa/embed.py` | Turns text into vectors. Two backends behind one interface: TF-IDF (keyword-based, always works) and sentence-transformers (meaning-based, optional install). |
| `docuqa/retrieve.py` | The vector index. Stores vectors in a NumPy file plus chunk metadata as JSON, and searches with cosine similarity. |
| `docuqa/answer.py` | Sends the retrieved passages to the Claude API with "answer only from this, and cite it" instructions. With no API key, returns the passages themselves (demo mode). |
| `app.py` | The command-line interface: `ingest` builds the index, `ask` answers a question. |

## How a question flows through the system

1. You type: `python app.py ask "How many vacation days do I get?"`
2. The saved index is loaded, and the question is embedded with the **same**
   embedder used for the documents (this matters — mixing embedders breaks
   the comparison).
3. Cosine similarity ranks every chunk; the top 4 come back with scores.
4. If an API key is set, those 4 passages go to Claude with the question;
   Claude answers from them and cites `[1]`, `[2]`, etc.
5. If there's no key, you see the 4 passages and their scores instead —
   the retrieval half of RAG, working for free.

## Six likely interview questions (with honest answers)

**1. "Why chunk the documents instead of embedding whole files?"**
"Retrieval works at passage level. A whole handbook embedded as one vector
averages every topic together, so nothing matches well. Small chunks let the
system pull exactly the vacation paragraph for a vacation question — and
keep the prompt to the LLM short and relevant."

**2. "Why did you use TF-IDF instead of a neural embedding model?"**
"Both are implemented behind the same interface. TF-IDF is the default
because it has zero downloads and runs anywhere, which makes the demo work
for anyone who clones it. The sentence-transformers backend is there and
switches on automatically when installed — in fact, on the machine I built
this on, the PyTorch download kept failing, which is exactly why the
fallback mattered. The trade-off is quality: TF-IDF matches keywords, the
neural model matches meaning."

**3. "How does the search actually rank passages?"**
"Cosine similarity. Every vector is normalised to length 1 when it's
created, so ranking is just a dot product between the question vector and
all chunk vectors — one NumPy matrix multiply. The highest scores are the
most similar passages."

**4. "How do you stop the AI from hallucinating answers?"**
"Three ways: the system prompt tells it to answer only from the provided
passages and to say it doesn't know when the answer isn't there; it only
ever sees the retrieved context, not the whole internet; and it has to cite
passage numbers, so a human can check every claim against the source."

**5. "Why store vectors in a NumPy file instead of a vector database?"**
"Scale. For a few thousand chunks, a `.npz` file and a matrix multiply are
simple, fast, and have no server to run. I'd move to FAISS or Chroma when
the corpus got big enough that loading everything into memory or scanning
every vector became the bottleneck — and the index class is the only place
that would change."

**6. "What would you improve next?"**
"Three things: use the semantic embedder by default once installed and
measure the ranking improvement; add a re-ranking step for the top results;
and add evaluation — a small set of questions with known answers so I can
score retrieval quality instead of eyeballing it."

## One honest line if asked "did you write all of this yourself?"

"I built it with AI assistance, and I can walk you through every file —
what it does, why it's structured that way, and where the trade-offs are."
(Only say this if it's true for how you present it — being able to explain
the code is the part that matters.)
