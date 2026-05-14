import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "askmyrepo")

GENERATION_MODEL = os.environ.get("GENERATION_MODEL", "claude-sonnet-4-6")
EXPANSION_MODEL = os.environ.get("EXPANSION_MODEL", "claude-haiku-4-5")

EMBED_MODEL = "jinaai/jina-embeddings-v2-base-code"
EMBED_DIM = 768

RERANK_MODEL = "BAAI/bge-reranker-base"

CHUNK_MAX_LINES = 60
TOP_K_VECTOR = 30
TOP_K_BM25 = 30
TOP_K_RERANK = 5
