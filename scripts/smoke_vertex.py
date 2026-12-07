
from __future__ import annotations

import sys

from app.config import get_settings
from app.embeddings import VertexEmbedder
from app.llm import GeminiLLM
from app.rag import ModelAnswer


def main() -> int:
    s = get_settings()
    if not s.project:
        print("FAIL: set GOOGLE_CLOUD_PROJECT first")
        return 1
    print(
        f"project={s.project} gen={s.gen_model}@{s.gen_location} embed={s.embed_model}@{s.embed_location}"
    )
    code = 0
    try:
        v = VertexEmbedder(
            project=s.project, location=s.embed_location, model=s.embed_model, dims=s.embed_dims
        ).embed_query("data retention")
        print(f"OK   embeddings: {len(v)} dims")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL embeddings: {exc}")
        code = 1
    try:
        out = GeminiLLM(
            project=s.project,
            location=s.gen_location,
            model=s.gen_model,
            thinking_level=s.thinking_level,
        ).generate_json("Reply as JSON.", "Say hello. found=true, citations=[1].", ModelAnswer)
        print(f"OK   gemini: {out[:120]}")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL gemini: {exc}")
        code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
