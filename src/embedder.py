"""Local code embeddings via sentence-transformers.

Uses jinaai/jina-embeddings-v2-base-code (768-dim) - trained on code, no API key
needed. First call downloads the model to the HuggingFace cache; later calls load
from disk. The model is held as a module-level singleton.
"""
from __future__ import annotations
from sentence_transformers import SentenceTransformer

from .config import EMBED_MODEL

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)
    return _model


def embed_documents(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Embed chunk texts for indexing."""
    model = _get_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    model = _get_model()
    vec = model.encode(
        [text],
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )[0]
    return vec.tolist()
