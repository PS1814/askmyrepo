"""Eval harness.

Recall@5: for each question, is at least one expected file in the top-5 retrieved chunks?
Citation accuracy: does the generated answer cite at least one expected file?
Faithfulness gate: does the answer avoid the `must_not_say` strings?

Run:  python -m evals.run
"""
from __future__ import annotations
import json
import time
from pathlib import Path

from src.indexer import index_repo
from src.retriever import retrieve
from src.reranker import rerank
from src.generator import answer


def _hits_expected(citations: list[str], expected_files: list[str]) -> bool:
    cited_paths = {c.split(":")[0] for c in citations}
    return any(f in cited_paths for f in expected_files)


def main():
    spec_path = Path(__file__).parent / "kvstore_qa.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    print(f"[eval] indexing {spec['repo_url']}")
    index_repo(spec["repo_url"])

    n = len(spec["questions"])
    recall_hits = 0
    citation_hits = 0
    faithfulness_hits = 0
    total_latency = 0.0
    total_input_tokens = 0
    total_output_tokens = 0

    for q in spec["questions"]:
        t0 = time.time()
        candidates = retrieve(spec["repo"], q["question"])
        top = rerank(q["question"], candidates)
        result = answer(q["question"], top)
        elapsed = time.time() - t0

        top_paths = {c.path for c in top}
        recall = any(f in top_paths for f in q["expected_files"])
        citation_ok = _hits_expected(result["citations"], q["expected_files"])
        faithful = not any(s.lower() in result["answer"].lower() for s in q["must_not_say"])

        recall_hits += int(recall)
        citation_hits += int(citation_ok)
        faithfulness_hits += int(faithful)
        total_latency += elapsed
        if result["usage"]:
            total_input_tokens += result["usage"]["input_tokens"]
            total_output_tokens += result["usage"]["output_tokens"]

        mark = "OK " if (recall and citation_ok and faithful) else "FAIL"
        print(f"[{mark}] {q['id']:<14}  recall={recall}  cite={citation_ok}  faithful={faithful}  ({elapsed:.1f}s)")

    print()
    print(f"Recall@5         : {recall_hits}/{n} ({recall_hits / n:.0%})")
    print(f"Citation accuracy: {citation_hits}/{n} ({citation_hits / n:.0%})")
    print(f"Faithfulness     : {faithfulness_hits}/{n} ({faithfulness_hits / n:.0%})")
    print(f"Avg latency      : {total_latency / n:.2f}s")
    print(f"Avg input tokens : {total_input_tokens / n:.0f}")
    print(f"Avg output tokens: {total_output_tokens / n:.0f}")


if __name__ == "__main__":
    main()
