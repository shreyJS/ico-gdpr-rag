"""Split a document into overlapping, heading-aware chunks.

Why chunk? Embedding a whole page gives one blurry vector. Small chunks let
retrieval pull back the exact passage that answers the question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS = 1100
OVERLAP_CHARS = 150


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    url: str
    section: str
    text: str


def _sections(text: str) -> list[tuple[str, list[str]]]:
    """Group paragraphs under the most recent '## heading' line."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if block.startswith("## "):
            heading, _, rest = block.partition("\n")
            sections.append((heading[3:].strip(), []))
            block = rest.strip()
            if not block:
                continue
        sections[-1][1].append(block)
    return [(h, paras) for h, paras in sections if paras]


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Break an oversized paragraph on sentence boundaries (hard-cut as a last resort)."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while len(sentence) > max_chars:
            parts.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + len(sentence) + 1 > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts


def _tail(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    cut = text[-n:]
    space = cut.find(" ")
    return cut[space + 1 :] if space != -1 else cut


def chunk_document(
    text: str,
    *,
    title: str,
    url: str,
    doc_id: str,
    max_chars: int = MAX_CHARS,
    overlap: int = OVERLAP_CHARS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, paragraphs in _sections(text):
        pieces = [p for para in paragraphs for p in _split_long(para, max_chars)]
        current = ""
        for piece in pieces:
            if current and len(current) + len(piece) + 2 > max_chars:
                chunks.append(_make(chunks, doc_id, title, url, section, current))
                current = f"{_tail(current, overlap)}\n\n{piece}" if overlap else piece
            else:
                current = f"{current}\n\n{piece}".strip()
        if current:
            chunks.append(_make(chunks, doc_id, title, url, section, current))
    return chunks


def _make(existing: list[Chunk], doc_id: str, title: str, url: str, section: str, text: str):
    return Chunk(
        id=f"{doc_id}-{len(existing):03d}", title=title, url=url, section=section, text=text.strip()
    )
