"""Qdrant + BM25 indexer.

For each repo we maintain:
- A Qdrant collection (dense vectors over chunk text)
- An in-memory bm25s index, keyed by repo, of the same chunks in the same order

In v0 the BM25 index is rebuilt on each process start. v1 should persist it to disk
alongside the Qdrant collection.
"""
from __future__ import annotations
import shutil
import uuid
from pathlib import Path
import bm25s
from git import Repo
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue,
)

from .chunker import Chunk, chunk_repo
from .config import (
    QDRANT_URL, QDRANT_COLLECTION, EMBED_DIM,
)
from .embedder import embed_documents


_client = QdrantClient(url=QDRANT_URL)

# In-memory state. For multi-process deployment this needs externalizing.
_bm25_by_repo: dict[str, bm25s.BM25] = {}
_chunks_by_repo: dict[str, list[Chunk]] = {}


def _ensure_collection() -> None:
    existing = {c.name for c in _client.get_collections().collections}
    if QDRANT_COLLECTION not in existing:
        _client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )


def clone_repo(repo_url: str, dest: Path) -> str:
    """Clone shallow, return 'owner/repo' identifier."""
    parts = repo_url.rstrip("/").removesuffix(".git").split("/")
    repo_id = f"{parts[-2]}/{parts[-1]}"

    if dest.exists():
        shutil.rmtree(dest)
    Repo.clone_from(repo_url, dest, depth=1)
    return repo_id


def index_repo(repo_url: str, workdir: Path = Path("repos")) -> dict:
    workdir.mkdir(exist_ok=True)
    local_path = workdir / repo_url.rstrip("/").split("/")[-1].removesuffix(".git")

    repo_id = clone_repo(repo_url, local_path)
    chunks = chunk_repo(repo_id, local_path)
    if not chunks:
        return {"repo": repo_id, "chunks": 0, "warning": "no supported files found"}

    _ensure_collection()

    texts = [c.text for c in chunks]
    vectors = embed_documents(texts)

    _client.delete(
        collection_name=QDRANT_COLLECTION,
        points_selector=Filter(must=[FieldCondition(key="repo", match=MatchValue(value=repo_id))]),
    )

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={
                "repo": c.repo,
                "path": c.path,
                "language": c.language,
                "symbol": c.symbol,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "text": c.text,
            },
        )
        for c, vec in zip(chunks, vectors)
    ]
    _client.upsert(collection_name=QDRANT_COLLECTION, points=points)

    tokenized = bm25s.tokenize([c.text for c in chunks], stopwords="en")
    retriever = bm25s.BM25()
    retriever.index(tokenized)
    _bm25_by_repo[repo_id] = retriever
    _chunks_by_repo[repo_id] = chunks

    return {"repo": repo_id, "chunks": len(chunks)}


def get_qdrant_client() -> QdrantClient:
    return _client


def get_bm25(repo: str) -> tuple[bm25s.BM25, list[Chunk]] | None:
    if repo not in _bm25_by_repo:
        return None
    return _bm25_by_repo[repo], _chunks_by_repo[repo]
