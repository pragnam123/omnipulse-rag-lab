"""Extractive context compressor that trims low-signal sentences inside token budgets."""

from __future__ import annotations

import re
from dataclasses import dataclass

from omnipulse.retriever import RankedChunk, tokenize


SENT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class CompressionResult:
    compressed_context: str
    original_tokens: int
    compressed_tokens: int
    savings_ratio: float


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def compress_context(query: str, chunks: list[RankedChunk], max_tokens: int = 120) -> CompressionResult:
    """Keep the highest query-relevant sentences across retrieved chunks within max_tokens."""
    q_set = set(tokenize(query))
    full_text = "\n".join(c.chunk.text for c in chunks)
    orig_tokens = estimate_tokens(full_text)

    scored_sents: list[tuple[float, int, str]] = []
    order = 0
    for rank, rc in enumerate(chunks):
        for sent in SENT_RE.split(rc.chunk.text.strip()):
            s_tokens = set(tokenize(sent))
            if not s_tokens:
                continue
            overlap = len(q_set & s_tokens) / max(1, len(q_set))
            score = overlap * 0.75 + rc.rerank_score * 0.25 - rank * 0.03
            scored_sents.append((score, order, sent.strip()))
            order += 1

    scored_sents.sort(key=lambda x: x[0], reverse=True)

    chosen: list[tuple[int, str]] = []
    used = 0
    for _, ord_idx, sent in scored_sents:
        t = estimate_tokens(sent)
        if used + t > max_tokens and chosen:
            continue
        chosen.append((ord_idx, sent))
        used += t

    chosen.sort(key=lambda x: x[0])
    compressed = " ".join(s for _, s in chosen)
    comp_tokens = estimate_tokens(compressed)
    savings = round(max(0.0, 1.0 - (comp_tokens / max(1, orig_tokens))), 3)

    return CompressionResult(
        compressed_context=compressed,
        original_tokens=orig_tokens,
        compressed_tokens=comp_tokens,
        savings_ratio=savings,
    )
