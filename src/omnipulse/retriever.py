"""Two-stage hybrid retrieval (vector + BM25) with MMR diversity & phrase reranking."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from omnipulse.chunker import Chunk


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def embed_local(text: str, dim: int = 128) -> list[float]:
    tokens = tokenize(text)
    if not tokens:
        return [0.0] * dim
    vec = [0.0] * dim
    grams = tokens + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for g in grams:
        d = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(d[:4], "big") % dim
        sign = 1.0 if (d[4] & 1) == 0 else -1.0
        vec[idx] += sign * (1.35 if "_" in g else 1.0)
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if (na and nb) else 0.0


@dataclass
class RankedChunk:
    chunk: Chunk
    stage1_score: float
    rerank_score: float


class TwoStageRetriever:
    """Indexes chunks and performs Stage-1 hybrid recall + Stage-2 MMR & phrase reranking."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []
        self._tokens: list[list[str]] = []

    def index_chunks(self, chunks: list[Chunk]) -> int:
        for ch in chunks:
            self.chunks.append(ch)
            self._vectors.append(embed_local(ch.text, self.dim))
            self._tokens.append(tokenize(ch.text))
        return len(chunks)

    def retrieve_baseline(self, query: str, top_k: int = 3) -> list[RankedChunk]:
        """Stage-1 vector-only baseline without BM25 or reranking."""
        q_vec = embed_local(query, self.dim)
        scored = [
            RankedChunk(chunk=ch, stage1_score=round(cosine(q_vec, v), 4), rerank_score=round(cosine(q_vec, v), 4))
            for ch, v in zip(self.chunks, self._vectors)
        ]
        scored.sort(key=lambda r: r.stage1_score, reverse=True)
        return scored[:top_k]

    def retrieve_hybrid_reranked(self, query: str, top_k: int = 3, mmr_lambda: float = 0.78) -> list[RankedChunk]:
        """Stage-1 (Vector + BM25 RRF) -> Stage-2 (Phrase/Section Rerank + MMR diversity)."""
        if not self.chunks:
            return []

        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        q_vec = embed_local(query, self.dim)
        q_lower = query.lower()

        n_docs = len(self.chunks)
        avg_dl = sum(len(t) for t in self._tokens) / max(1, n_docs)
        df: Counter[str] = Counter()
        for t in self._tokens:
            for term in set(t):
                df[term] += 1

        k1, b = 1.5, 0.75
        stage1: list[tuple[int, float]] = []
        for idx, ch in enumerate(self.chunks):
            dt = self._tokens[idx]
            tf = Counter(dt)
            bm25 = 0.0
            for qt in q_tokens:
                if qt in tf:
                    idf = math.log(1 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                    denom = tf[qt] + k1 * (1 - b + b * (len(dt) / max(1.0, avg_dl)))
                    bm25 += idf * ((tf[qt] * (k1 + 1)) / max(1e-9, denom))
            v_sim = max(0.0, cosine(q_vec, self._vectors[idx]))
            stage1.append((idx, v_sim * 0.55 + min(1.0, bm25 / 6.0) * 0.45))

        stage1.sort(key=lambda x: x[1], reverse=True)
        pool = stage1[: max(top_k * 4, 8)]

        # Cross-signal rerank: stage1 + bigram phrase match + section title alignment
        q_bigrams = {f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)}
        rerank_map: dict[int, float] = {}
        for idx, s1 in pool:
            text_l = self.chunks[idx].text.lower()
            sec_tokens = set(tokenize(self.chunks[idx].section))
            phrase_hits = sum(1 for bg in q_bigrams if bg in text_l) / max(1, len(q_bigrams))
            sec_overlap = len(q_set & sec_tokens) / max(1, len(q_set))
            exact_phrase = 0.15 if len(q_lower) >= 6 and q_lower in text_l else 0.0
            rerank_map[idx] = s1 * 0.55 + phrase_hits * 0.25 + sec_overlap * 0.20 + exact_phrase

        # Greedy Maximal Marginal Relevance (MMR) selection
        selected_indices: list[int] = []
        candidates = [idx for idx, _ in pool]
        while candidates and len(selected_indices) < top_k:
            best_idx = -1
            best_mmr = -1e9
            for c_idx in candidates:
                rel = rerank_map[c_idx]
                red = max((cosine(self._vectors[c_idx], self._vectors[s]) for s in selected_indices), default=0.0)
                mmr = mmr_lambda * rel - (1.0 - mmr_lambda) * red
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = c_idx
            selected_indices.append(best_idx)
            candidates.remove(best_idx)

        s1_lookup = dict(stage1)
        return [
            RankedChunk(
                chunk=self.chunks[i],
                stage1_score=round(s1_lookup[i], 4),
                rerank_score=round(rerank_map[i], 4),
            )
            for i in selected_indices
        ]
