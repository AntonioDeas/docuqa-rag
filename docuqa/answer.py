"""Answer generation for DocuQA.

Two modes:

* **LLM mode** — when ``ANTHROPIC_API_KEY`` is set, the retrieved passages are
  sent to the Claude API with an instruction to answer only from that context
  and to cite sources like [1], [2].
* **Keyless demo mode** — with no API key the app still runs end to end: it
  returns the top retrieved passages with their similarity scores, clearly
  labelled as retrieval-only, so anyone can clone the repo and try the
  retrieval half of RAG for free.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .retrieve import SearchResult

DEFAULT_MODEL = "claude-sonnet-4-5"

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "If the answer is not in the context, say you don't know based on the "
    "documents. Cite the passages you used with bracketed numbers like [1] "
    "or [2] after the relevant sentences. Be concise."
)


@dataclass
class Answer:
    question: str
    mode: str  # "llm" or "retrieval-demo"
    text: str
    results: list[SearchResult] = field(default_factory=list)

    def render(self) -> str:
        lines: list[str] = []
        if self.mode == "retrieval-demo":
            lines.append(
                "MODE: retrieval demo (no ANTHROPIC_API_KEY set — showing the "
                "passages a language model would answer from, with scores)"
            )
            lines.append("")
            for i, r in enumerate(self.results, start=1):
                lines.append(f"[{i}] {r.chunk.source} (score {r.score:.3f})")
                lines.append(r.chunk.text)
                lines.append("")
        else:
            lines.append(self.text)
            lines.append("")
            lines.append("Sources:")
            for i, r in enumerate(self.results, start=1):
                lines.append(f"[{i}] {r.chunk.source} (score {r.score:.3f})")
        return "\n".join(lines).strip()


def _build_context(results: list[SearchResult]) -> str:
    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(f"[{i}] Source: {r.chunk.source}\n{r.chunk.text}")
    return "\n\n".join(blocks)


def answer_question(
    question: str,
    results: list[SearchResult],
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> Answer:
    """Answer ``question`` from retrieved ``results``.

    Falls back to keyless demo mode when no API key is available.
    """
    key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return Answer(question=question, mode="retrieval-demo", text="", results=results)

    import anthropic

    client = anthropic.Anthropic(api_key=key)
    message = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Context passages:\n\n{_build_context(results)}\n\n"
                    f"Question: {question}"
                ),
            }
        ],
    )
    text = "".join(block.text for block in message.content if block.type == "text")
    return Answer(question=question, mode="llm", text=text.strip(), results=results)
