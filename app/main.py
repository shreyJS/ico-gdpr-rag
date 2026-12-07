"""FastAPI app: POST /ask, GET /health, and a small web UI at /."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .config import Settings, get_settings
from .rag import RagService
from .security import clean_text, redact_pii

log = logging.getLogger("rag")
logging.basicConfig(level=logging.INFO, format="%(message)s")
STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v


class CitationOut(BaseModel):
    id: int
    title: str
    url: str
    section: str
    snippet: str


class AskResponse(BaseModel):
    request_id: str
    found: bool
    answer: str
    citations: list[CitationOut]
    latency_ms: int


class RateLimiter:
    """Sliding-window limiter per client IP.

    In memory, so it is per Cloud Run instance. Good enough to stop a demo being hammered;
    production would use Cloud Armor or an API gateway.
    """

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return False
        q.append(now)
        return True


def build_service(s: Settings) -> RagService:
    from .embeddings import VertexEmbedder
    from .llm import GeminiLLM
    from .store import InMemoryStore

    return RagService(
        store=InMemoryStore.load(s.index_dir, expect_model=s.embed_model, expect_dims=s.embed_dims),
        embedder=VertexEmbedder(
            project=s.project, location=s.embed_location, model=s.embed_model, dims=s.embed_dims
        ),
        llm=GeminiLLM(
            project=s.project,
            location=s.gen_location,
            model=s.gen_model,
            thinking_level=s.thinking_level,
        ),
        top_k=s.top_k,
        min_score=s.min_score,
    )


def create_app(rag: RagService | None = None, settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    limiter = RateLimiter(s.rate_limit_per_min)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rag = rag or build_service(s)
        yield

    app = FastAPI(title="ICO UK GDPR guidance Q&A", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "chunks": len(request.app.state.rag.store), "model": s.gen_model}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(429, "Too many requests. Please wait a minute.")
        if len(body.question) > s.max_question_chars:
            raise HTTPException(422, f"Question must be under {s.max_question_chars} characters.")

        # Data minimisation: redact personal identifiers before they reach the model or logs.
        question, redactions = redact_pii(clean_text(body.question))
        request_id = uuid.uuid4().hex[:12]
        result = request.app.state.rag.ask(question)

        # Privacy: we log metadata only, never the question or answer text.
        log.info(
            json.dumps(
                {
                    "event": "ask",
                    "request_id": request_id,
                    "question_chars": len(question),
                    "question_hash": hashlib.sha256(question.encode()).hexdigest()[:10],
                    "pii_redactions": redactions,
                    "found": result.found,
                    "reason": result.reason,
                    "top_score": round(result.top_score, 3),
                    "citations": [c.id for c in result.citations],
                    "latency_ms": result.latency_ms,
                }
            )
        )
        return AskResponse(
            request_id=request_id,
            found=result.found,
            answer=result.answer,
            citations=[CitationOut(**c.__dict__) for c in result.citations],
            latency_ms=result.latency_ms,
        )

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
