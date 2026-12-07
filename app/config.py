"""Settings read from environment variables, with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    project: str = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    # London keeps ML processing in the UK
    gen_location: str = os.environ.get("GEN_LOCATION", "europe-west2")
    embed_location: str = os.environ.get("EMBED_LOCATION", "europe-west2")
    gen_model: str = os.environ.get("GEN_MODEL", "gemini-3.5-flash")
    embed_model: str = os.environ.get("EMBED_MODEL", "gemini-embedding-001")
    embed_dims: int = _int("EMBED_DIMS", 768)
    top_k: int = _int("TOP_K", 5)
    # Cosine similarity below this means "the docs don't cover it": we skip the LLM entirely.
    min_score: float = _float("MIN_SCORE", 0.40)
    index_dir: str = os.environ.get("INDEX_DIR", "data/index")
    # "low" keeps answers fast/cheap. Set THINKING_LEVEL="" to send no thinking config at all.
    thinking_level: str = os.environ.get("THINKING_LEVEL", "low")
    max_question_chars: int = _int("MAX_QUESTION_CHARS", 500)
    rate_limit_per_min: int = _int("RATE_LIMIT_PER_MIN", 10)


def get_settings() -> Settings:
    return Settings()
