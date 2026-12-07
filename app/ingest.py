"""Ingestion pipeline: raw text files -> chunks -> embeddings -> saved index.

Run:  python -m app.ingest --raw data/raw --out data/index
Each raw file starts with a small header (TITLE:, URL:, ...) then a blank line, then the text.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from .chunking import Chunk, chunk_document
from .config import get_settings
from .store import InMemoryStore


def parse_raw(path: Path) -> tuple[dict[str, str], str]:
    head, _, body = path.read_text(encoding="utf-8").partition("\n\n")
    meta = {}
    for line in head.splitlines():
        key, _, value = line.partition(":")
        meta[key.strip().upper()] = value.strip()
    return meta, body


def build_chunks(raw_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(raw_dir.glob("*.txt")):
        meta, body = parse_raw(path)
        chunks += chunk_document(
            body, title=meta.get("TITLE", path.stem), url=meta.get("URL", ""), doc_id=path.stem
        )
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """Prefix title + section so a chunk like 'Yes, within 72 hours' still carries its topic."""
    return f"{chunk.title} - {chunk.section}\n{chunk.text}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/index")
    args = parser.parse_args()

    from .embeddings import VertexEmbedder

    s = get_settings()
    chunks = build_chunks(Path(args.raw))
    if not chunks:
        raise SystemExit(f"No .txt files found in {args.raw}. Run scripts/fetch_docs.py first.")
    print(f"{len(chunks)} chunks from {len(list(Path(args.raw).glob('*.txt')))} documents")

    embedder = VertexEmbedder(
        project=s.project, location=s.embed_location, model=s.embed_model, dims=s.embed_dims
    )
    vectors = embedder.embed_documents([embedding_text(c) for c in chunks])
    meta = {
        "embed_model": s.embed_model,
        "dims": s.embed_dims,
        "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "chunks": len(chunks),
    }
    InMemoryStore(chunks, vectors, meta).save(args.out)
    print(f"Saved index to {args.out}")


if __name__ == "__main__":
    main()
