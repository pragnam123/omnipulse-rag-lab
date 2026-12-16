"""FastAPI endpoints for batch ingestion, two-stage retrieval, context compression, and ablations."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from evals.ablation import run_ablation
from omnipulse.chunker import chunk_semantic
from omnipulse.compressor import compress_context
from omnipulse.retriever import TwoStageRetriever


class DocumentItem(BaseModel):
    doc_id: str
    text: str


class BatchIngestRequest(BaseModel):
    documents: list[DocumentItem]


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3
    max_context_tokens: int = 120


def create_app() -> FastAPI:
    app = FastAPI(title="OmniPulse RAG & Reranker Lab", version="0.1.0")
    retriever = TwoStageRetriever()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ingest/batch")
    async def ingest_batch(req: BatchIngestRequest) -> dict[str, Any]:
        total = 0
        for doc in req.documents:
            chunks = chunk_semantic(doc.doc_id, doc.text)
            total += retriever.index_chunks(chunks)
        return {"documents_ingested": len(req.documents), "chunks_indexed": total}

    @app.post("/v1/query")
    async def query_rag(req: QueryRequest) -> dict[str, Any]:
        hits = retriever.retrieve_hybrid_reranked(req.query, top_k=req.top_k)
        comp = compress_context(req.query, hits, max_tokens=req.max_context_tokens)
        return {
            "hits": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "doc_id": h.chunk.doc_id,
                    "section": h.chunk.section,
                    "stage1_score": h.stage1_score,
                    "rerank_score": h.rerank_score,
                }
                for h in hits
            ],
            "compressed_context": comp.compressed_context,
            "original_tokens": comp.original_tokens,
            "compressed_tokens": comp.compressed_tokens,
            "token_savings_ratio": comp.savings_ratio,
        }

    @app.get("/v1/ablation")
    async def get_ablation() -> dict[str, Any]:
        return run_ablation()

    return app


app = create_app()
