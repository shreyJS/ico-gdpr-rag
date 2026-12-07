import json
import logging

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.conftest import make_service
from tests.test_rag import llm_json


def client(store, **overrides):
    s = Settings(**overrides)
    return TestClient(create_app(make_service(store, llm_json()), s))


def test_health(store):
    with client(store) as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["chunks"] == 3


def test_ask_returns_answer_and_citations(store):
    with client(store) as c:
        r = c.post("/ask", json={"question": "report a breach to the ICO within 72 hours"})
        body = r.json()
        assert r.status_code == 200 and body["found"] and body["citations"][0]["id"] == 1


def test_validation_rejects_empty_and_too_long(store):
    with client(store, max_question_chars=50) as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422
        assert c.post("/ask", json={"question": "   "}).status_code == 422
        assert c.post("/ask", json={"question": "x" * 51}).status_code == 422
        assert c.post("/ask", json={}).status_code == 422


def test_rate_limit(store):
    with client(store, rate_limit_per_min=2) as c:
        codes = [
            c.post("/ask", json={"question": "retention period?"}).status_code for _ in range(4)
        ]
        assert codes == [200, 200, 429, 429]


def test_logs_never_contain_question_text_or_pii(store, caplog):
    secret = "my email is jane.doe@example.com and the breach question"
    with caplog.at_level(logging.INFO, logger="rag"), client(store) as c:
        c.post("/ask", json={"question": secret})
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "jane.doe" not in text and "breach question" not in text
    record = json.loads(caplog.records[-1].getMessage())
    assert record["pii_redactions"] == 1


def test_ui_served(store):
    with client(store) as c:
        r = c.get("/")
        assert r.status_code == 200 and "textContent" in r.text and "innerHTML" not in r.text
