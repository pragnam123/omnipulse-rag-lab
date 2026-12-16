"""Tests for OmniPulse semantic chunking, two-stage MMR reranking, context compression, and API."""

from fastapi.testclient import TestClient

from evals.ablation import run_ablation
from omnipulse.api import create_app
from omnipulse.chunker import chunk_fixed, chunk_semantic
from omnipulse.compressor import compress_context
from omnipulse.retriever import TwoStageRetriever


def test_semantic_chunker_preserves_sections() -> None:
    text = "# Auth\nUse JWT tokens.\n\n# Scaling\nUse HNSW vector indexes."
    chunks = chunk_semantic("d1", text)
    assert len(chunks) == 2
    assert chunks[0].section == "Auth"
    assert chunks[1].section == "Scaling"
    assert len(chunk_fixed("d1", text * 10, max_words=10, overlap=2)) > 2


def test_reranker_and_context_compression() -> None:
    ret = TwoStageRetriever()
    ret.index_chunks(
        chunk_semantic(
            "d1",
            "# Billing\nIgnore unrelated footer notes. Stripe webhooks validate HMAC signatures. Extra padding sentence here.",
        )
    )
    ret.index_chunks(chunk_semantic("d2", "# Routing\nFastAPI handles SSE streaming endpoints cleanly."))

    hits = ret.retrieve_hybrid_reranked("How do Stripe webhooks validate HMAC signatures?", top_k=2)
    assert hits[0].chunk.doc_id == "d1"

    comp = compress_context("Stripe webhooks HMAC signatures", hits, max_tokens=25)
    assert "HMAC" in comp.compressed_context
    assert comp.compressed_tokens <= comp.original_tokens


def test_fastapi_batch_ingest_query_and_ablation() -> None:
    client = TestClient(create_app())
    assert client.get("/health").json()["status"] == "ok"

    ing = client.post(
        "/v1/ingest/batch",
        json={
            "documents": [
                {"doc_id": "d1", "text": "# Caching\nRedis semantic cache lowers latency under 40ms."},
                {"doc_id": "d2", "text": "# Eval\nGroundedness evals verify citations before output."},
            ]
        },
    )
    assert ing.status_code == 200
    assert ing.json()["chunks_indexed"] == 2

    q = client.post("/v1/query", json={"query": "How does Redis semantic cache lower latency?", "top_k": 2})
    assert q.status_code == 200
    assert q.json()["hits"][0]["doc_id"] == "d1"

    abl = client.get("/v1/ablation")
    assert abl.status_code == 200
    assert abl.json()["improved_or_equal"] is True


def test_ablation_harness_passes() -> None:
    report = run_ablation()
    assert report["improved_or_equal"] is True
