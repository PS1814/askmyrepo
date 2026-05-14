"""Local cross-encoder reranker.

Scores each (query, chunk) pair jointly with a cross-encoder and returns the
top-K candidates. Cross-encoders are slower per pair than bi-encoders but much
more accurate, which is why we apply them only to the ~30 candidates that
survived hybrid retrieval + RRF.
"""
from __future__ import annotations
from sentence_transformers import CrossEncoder

from .chunker import Chunk
from .config import RERANK_MODEL, TOP_K_RERANK

_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(RERANK_MODEL)
    return _model


def rerank(question: str, candidates: list[Chunk], top_k: int = TOP_K_RERANK) -> list[Chunk]:
    if not candidates:
        return []

    model = _get_model()
    pairs = [(question, f"{c.path}:{c.start_line}\n{c.text}") for c in candidates]
    scores = model.predict(pairs, show_progress_bar=False)

    ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)
    return [c for c, _ in ranked[:top_k]]
