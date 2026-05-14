"""Generate a grounded answer from retrieved chunks.

The system prompt is constant per request and gets `cache_control` so repeat
queries against the same repo amortize its cost. Citations are mandatory -
the prompt requires every claim be followed by [path:line].
"""
from __future__ import annotations
import anthropic

from .chunker import Chunk
from .config import ANTHROPIC_API_KEY, GENERATION_MODEL


_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

SYSTEM_PROMPT = """You answer questions about a codebase using ONLY the provided code chunks.

Rules:
1. Cite every factual claim with [path:start_line].
2. If the chunks do not contain enough information to answer, say so explicitly. Do not invent code.
3. Quote short snippets when useful, but keep the answer focused on the question.
4. Prefer the most specific chunk over the most general one when both are relevant.
5. If multiple chunks contribute to the same claim, cite all of them.
"""


def _format_chunks(chunks: list[Chunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(
            f"--- {c.path}:{c.start_line}-{c.end_line}  symbol={c.symbol}  lang={c.language}\n"
            f"{c.text}"
        )
    return "\n\n".join(parts)


def answer(question: str, chunks: list[Chunk]) -> dict:
    """Returns {answer, citations, usage}."""
    if not chunks:
        return {
            "answer": "No relevant chunks were retrieved. The repo may not be indexed, or the question is outside its scope.",
            "citations": [],
            "usage": None,
        }

    context = _format_chunks(chunks)
    user_message = (
        f"Question: {question}\n\n"
        f"Code chunks:\n\n{context}\n\n"
        "Answer the question using only these chunks, with [path:line] citations."
    )

    resp = _client.messages.create(
        model=GENERATION_MODEL,
        max_tokens=1500,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_message}],
    )

    text = next(b.text for b in resp.content if b.type == "text")
    return {
        "answer": text,
        "citations": [c.citation for c in chunks],
        "usage": {
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "cache_read": resp.usage.cache_read_input_tokens,
            "cache_creation": resp.usage.cache_creation_input_tokens,
        },
    }
