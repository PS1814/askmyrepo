"""Hybrid retrieval: BM25 + dense vector, fused with Reciprocal Rank Fusion.

Why hybrid? Vector search captures semantics ("how does cleanup work?") but misses
exact symbol names. BM25 catches symbol names like `purge_expired` but misses
synonyms. Combining both via RRF beats either alone on code Q&A.
"""
from __future__ import annotations
import anthropic
import bm25s
from qdrant_client.models import Filter, FieldCondition, MatchValue

from .chunker import Chunk
from .config import (
    ANTHROPIC_API_KEY, EXPANSION_MODEL, QDRANT_COLLECTION,
    TOP_K_VECTOR, TOP_K_BM25,
)
from .embedder import embed_query
from .indexer import get_qdrant_client, get_bm25


_anthropic = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def expand_query(question: str) -> list[str]:
    """Rewrite a user question into 3 search-optimal queries.

    Adds synonyms and likely symbol-name candidates. Uses Haiku for speed/cost.
    Falls back to the original question if the call fails.
    """
    prompt = (
        "You rewrite a user's question about a codebase into 3 short search queries. "
        "Each query should target a different angle: one with likely function/class names, "
        "one with the conceptual phrasing, one with adjacent technical terms. "
        "Output exactly 3 lines, one query per line, no numbering or punctuation.\n\n"
        f"Question: {question}"
    )
    try:
        resp = _anthropic.messages.create(
            model=EXPANSION_MODEL,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        text = next(b.text for b in resp.content if b.type == "text")
        queries = [q.strip() for q in text.splitlines() if q.strip()][:3]
        return queries or [question]
    except Exception:
        return [question]


def _vector_search(repo: str, query: str, limit: int) -> list[tuple[Chunk, float]]:
    client = get_qdrant_client()
    vec = embed_query(query)
    hits = client.search(
        collection_name=QDRANT_COLLECTION,
        query_vector=vec,
        query_filter=Filter(
            must=[FieldCondition(key="repo", match=MatchValue(value=repo))]
        ),
        limit=limit,
    )
    out: list[tuple[Chunk, float]] = []
    for h in hits:
        p = h.payload
        chunk = Chunk(
            repo=p["repo"], path=p["path"], language=p["language"],
            symbol=p["symbol"], start_line=p["start_line"], end_line=p["end_line"],
            text=p["text"],
        )
        out.append((chunk, h.score))
    return out


def _bm25_search(repo: str, query: str, limit: int) -> list[tuple[Chunk, float]]:
    bundle = get_bm25(repo)
    if bundle is None:
        return []
    retriever, chunks = bundle
    tokens = bm25s.tokenize([query], stopwords="en")
    results, scores = retriever.retrieve(tokens, k=min(limit, len(chunks)))
    out: list[tuple[Chunk, float]] = []
    for idx, score in zip(results[0], scores[0]):
        out.append((chunks[int(idx)], float(score)))
    return out


def _rrf_fuse(
    result_lists: list[list[tuple[Chunk, float]]],
    k: int = 60,
) -> list[Chunk]:
    """Reciprocal Rank Fusion. Each chunk's fused score is sum of 1/(k + rank)
    across all result lists it appears in. Robust against score-scale differences.
    """
    scores: dict[tuple[str, int], float] = {}
    chunk_by_key: dict[tuple[str, int], Chunk] = {}

    for results in result_lists:
        for rank, (chunk, _) in enumerate(results):
            key = (chunk.path, chunk.start_line)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            chunk_by_key[key] = chunk

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [chunk_by_key[key] for key, _ in ranked]


def retrieve(repo: str, question: str) -> list[Chunk]:
    """Run query expansion -> hybrid search -> RRF. Returns fused candidate list."""
    queries = expand_query(question)

    all_results: list[list[tuple[Chunk, float]]] = []
    for q in queries:
        all_results.append(_vector_search(repo, q, TOP_K_VECTOR))
        all_results.append(_bm25_search(repo, q, TOP_K_BM25))

    return _rrf_fuse(all_results)
