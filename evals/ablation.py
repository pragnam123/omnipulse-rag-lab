"""IR Ablation Harness: Fixed-Chunk Baseline vs. Semantic Chunking + Two-Stage Reranker + Compression."""

from __future__ import annotations

import json
import math

from omnipulse.chunker import chunk_fixed, chunk_semantic
from omnipulse.compressor import compress_context
from omnipulse.retriever import TwoStageRetriever


CORPUS = [
    (
        "doc_latency",
        "# Serving Latency\n"
        "Time to first token drops under 250ms when FastAPI streams SSE tokens directly from upstream.\n\n"
        "# Cost Controls\n"
        "Semantic caching and prompt token compression reduce monthly LLM inference spend by 45 percent.",
    ),
    (
        "doc_pgvector",
        "# Vector Indexing\n"
        "PostgreSQL pgvector uses HNSW indexes for low-latency cosine similarity search at scale.\n\n"
        "# Hybrid Fusion\n"
        "Combining dense embeddings with PostgreSQL GIN full-text BM25 improves exact-match SKU recall.",
    ),
    (
        "doc_agents",
        "# Tool Orchestration\n"
        "Tool-calling agents require strict Pydantic schemas and bounded retry budgets to prevent infinite loops.\n\n"
        "# Memory Decay\n"
        "Long-term business memory ranks items by semantic relevance, importance weight, and exponential recency decay.",
    ),
    (
        "doc_evals",
        "# Hallucination Detection\n"
        "Groundedness evaluators check claim-to-evidence overlap before returning decisions to enterprise users.\n\n"
        "# Observability\n"
        "Structured trace spans capture retrieval latency, token usage, and fallback activation per request.",
    ),
]

EVAL_QUERIES = [
    ("How does pgvector combine HNSW cosine similarity with BM25 full-text search?", "doc_pgvector"),
    ("How do we keep time to first token under 250ms in FastAPI SSE streaming?", "doc_latency"),
    ("How does long-term business memory score recency decay and importance?", "doc_agents"),
    ("How do groundedness evaluators detect hallucinations before returning decisions?", "doc_evals"),
]


def _metrics(retriever: TwoStageRetriever, use_rerank: bool) -> dict[str, float]:
    recalls = []
    mrrs = []
    ndcgs = []
    savings = []

    for q, expected_doc in EVAL_QUERIES:
        hits = retriever.retrieve_hybrid_reranked(q, top_k=3) if use_rerank else retriever.retrieve_baseline(q, top_k=3)
        doc_ids = [h.chunk.doc_id for h in hits]
        recalls.append(1.0 if expected_doc in doc_ids else 0.0)
        if expected_doc in doc_ids:
            rank = doc_ids.index(expected_doc) + 1
            mrrs.append(1.0 / rank)
            ndcgs.append(1.0 / math.log2(rank + 1))
        else:
            mrrs.append(0.0)
            ndcgs.append(0.0)
        comp = compress_context(q, hits, max_tokens=55)
        savings.append(comp.savings_ratio)

    n = len(EVAL_QUERIES)
    return {
        "recall_at_3": round(sum(recalls) / n, 3),
        "mrr": round(sum(mrrs) / n, 3),
        "ndcg_at_3": round(sum(ndcgs) / n, 3),
        "avg_token_savings_ratio": round(sum(savings) / n, 3),
    }


def run_ablation() -> dict[str, object]:
    base_ret = TwoStageRetriever()
    for doc_id, text in CORPUS:
        base_ret.index_chunks(chunk_fixed(doc_id, text))

    sem_ret = TwoStageRetriever()
    for doc_id, text in CORPUS:
        sem_ret.index_chunks(chunk_semantic(doc_id, text))

    baseline = _metrics(base_ret, use_rerank=False)
    improved = _metrics(sem_ret, use_rerank=True)
    return {
        "baseline_fixed_vector": baseline,
        "semantic_hybrid_reranked": improved,
        "improved_or_equal": improved["mrr"] >= baseline["mrr"] and improved["recall_at_3"] == 1.0,
    }


if __name__ == "__main__":
    report = run_ablation()
    print(json.dumps(report, indent=2))
    if not report["improved_or_equal"]:
        raise SystemExit(1)
