# AskMyRepo

RAG over any GitHub repository. Point it at a repo, it clones, chunks the code AST-aware,
indexes into a vector DB, and lets you ask natural-language questions with file:line citations.

## What this demonstrates (the hard parts of RAG)

| Technique | Where |
| **AST-aware chunking** — functions/classes as atomic units, not arbitrary character splits | `src/chunker.py` |
| **Hybrid search** — BM25 (keyword) + dense vector (semantic), fused with RRF | `src/retriever.py` |
| **Query expansion** — LLM rewrites short questions into multiple search queries | `src/retriever.py` |
| **Reranking** — top-30 candidates narrowed to top-5 with a cross-encoder | `src/reranker.py` |
| **Citations** — every answer cites `file.cpp:42` so claims are grounded | `src/generator.py` |
| **Prompt caching** — system prompt is cached for ~90% cost reduction on repeated queries | `src/generator.py` |
| **Eval harness** — measurable recall@5 and citation accuracy on hand-labeled Q&A | `evals/run.py` |

## Architecture

```
GitHub URL
   |
   v
[1] Clone (shallow)
[2] AST-aware chunker  (tree-sitter: function/class as a chunk)
[3] Indexing
    - Embed each chunk           -> Qdrant
    - BM25 index over chunk text -> bm25s (in-memory)
   |
   v
Query
[a] Query expansion         (Claude Haiku: rewrite to 3 search queries)
[b] Hybrid retrieval        (top-30 vector + top-30 BM25, RRF fused)
[c] Rerank                  (cohere-rerank-3 -> top-5)
[d] Generate                (Claude Sonnet 4.6 with cached system prompt)
[e] Stream answer with [path:line] citations
```

## Quick start

```powershell
# 1. Install dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Start Qdrant
docker compose up -d qdrant

# 3. Configure API keys
copy .env.example .env
# Edit .env: ANTHROPIC_API_KEY, VOYAGE_API_KEY, COHERE_API_KEY (optional)

# 4. Run the API
uvicorn src.app:app --reload --port 8000
```

Then in another terminal:
```powershell
# Index a repo
curl -X POST http://localhost:8000/index -H "Content-Type: application/json" `
    -d '{"repo_url":"https://github.com/PS1814/kvstore"}'

# Ask a question
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" `
    -d '{"repo":"PS1814/kvstore","question":"How does the WAL get replayed?"}'
```

## Eval results

Run `python -m evals.run` to score the system on the labeled Q&A in `evals/kvstore_qa.json`.

| Metric | Score |
|---|---|
| Recall@5 (correct file in top 5 retrieved chunks) | TODO |
| Citation accuracy (answer cites a file that supports the claim) | TODO |
| Avg latency | TODO |
| Avg cost / query | TODO |

## TODOs (v0 -> v1)

- [ ] Streaming responses on `/ask`
- [ ] Streamlit UI at `app_streamlit.py`
- [ ] Persist BM25 index to disk (currently rebuilt per process)
- [ ] Deploy to Render with a Qdrant managed instance

## Acknowledgments

This project builds on the following open models and tools:

| Component | Model / Library | License |
|---|---|---|
| Code embeddings | [`jinaai/jina-embeddings-v2-base-code`](https://huggingface.co/jinaai/jina-embeddings-v2-base-code) | Apache 2.0 |
| Cross-encoder reranker | [`BAAI/bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base) | MIT |
| Answer generation + query expansion | [Claude](https://www.anthropic.com/claude) (Sonnet 4.6, Haiku 4.5) via the Anthropic API | Commercial API |
| AST parsing | [tree-sitter](https://tree-sitter.github.io/) + [tree-sitter-language-pack](https://github.com/Goldziher/tree-sitter-language-pack) | MIT |
| Vector store | [Qdrant](https://qdrant.tech/) | Apache 2.0 |
| Keyword retrieval | [`bm25s`](https://github.com/xhluca/bm25s) | MIT |
| Local model runtime | [sentence-transformers](https://www.sbert.net/) | Apache 2.0 |

All embedding and reranking models are downloaded on first use into the local
Hugging Face cache; no model weights are vendored in this repository.
