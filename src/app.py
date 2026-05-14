"""FastAPI app: POST /index to ingest a repo, POST /ask to query it."""
from __future__ import annotations
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .indexer import index_repo
from .retriever import retrieve
from .reranker import rerank
from .generator import answer

app = FastAPI(title="AskMyRepo", version="0.1.0")


class IndexRequest(BaseModel):
    repo_url: str


class AskRequest(BaseModel):
    repo: str           # "owner/name"
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/index")
def index(req: IndexRequest):
    try:
        result = index_repo(req.repo_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"index failed: {e}")
    return result


@app.post("/ask")
def ask(req: AskRequest):
    candidates = retrieve(req.repo, req.question)
    if not candidates:
        raise HTTPException(
            status_code=404,
            detail=f"No chunks for repo '{req.repo}'. Index it first via POST /index.",
        )
    top = rerank(req.question, candidates)
    return answer(req.question, top)
