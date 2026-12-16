"""Fixed-size vs. structure-aware semantic document chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_fixed(doc_id: str, text: str, max_words: int = 45, overlap: int = 10) -> list[Chunk]:
    """Naive fixed-word sliding window chunker (baseline)."""
    words = text.split()
    chunks: list[Chunk] = []
    step = max(1, max_words - overlap)
    idx = 0
    part = 0
    while idx < len(words):
        slice_words = words[idx : idx + max_words]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}_fix_{part}",
                doc_id=doc_id,
                section="body",
                text=" ".join(slice_words),
            )
        )
        part += 1
        if idx + max_words >= len(words):
            break
        idx += step
    return chunks


def chunk_semantic(doc_id: str, text: str, max_words: int = 65) -> list[Chunk]:
    """Structure-aware chunker preserving Markdown headings and paragraph integrity."""
    lines = text.splitlines()
    current_section = "Overview"
    buffer: list[str] = []
    chunks: list[Chunk] = []
    part = 0

    def flush() -> None:
        nonlocal part
        joined = " ".join(buffer).strip()
        if not joined:
            return
        words = joined.split()
        if len(words) <= max_words:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_sem_{part}",
                    doc_id=doc_id,
                    section=current_section,
                    text=f"[{current_section}] {joined}",
                    metadata={"section": current_section},
                )
            )
            part += 1
        else:
            # Split cleanly on sentence boundaries when a section exceeds max_words
            sentences = re.split(r"(?<=[.!?])\s+", joined)
            cur: list[str] = []
            cur_len = 0
            for sent in sentences:
                s_len = len(sent.split())
                if cur and cur_len + s_len > max_words:
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc_id}_sem_{part}",
                            doc_id=doc_id,
                            section=current_section,
                            text=f"[{current_section}] {' '.join(cur)}",
                            metadata={"section": current_section},
                        )
                    )
                    part += 1
                    cur = [sent]
                    cur_len = s_len
                else:
                    cur.append(sent)
                    cur_len += s_len
            if cur:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}_sem_{part}",
                        doc_id=doc_id,
                        section=current_section,
                        text=f"[{current_section}] {' '.join(cur)}",
                        metadata={"section": current_section},
                    )
                )
                part += 1

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            flush()
            buffer.clear()
            current_section = stripped.lstrip("#").strip() or "Overview"
        elif stripped == "":
            flush()
            buffer.clear()
        else:
            buffer.append(stripped)

    flush()
    return chunks
