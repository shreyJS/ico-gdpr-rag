# ICO UK GDPR guidance Q&A (RAG on Google Cloud)

A small, properly engineered retrieval-augmented generation (RAG) app. Ask a question about UK GDPR;
it retrieves passages from a fixed set of ICO guidance pages and answers **only from them, with
citations**. If the guidance doesn't cover the question, it says so instead of guessing.

**Live demo:** `https://ico-rag-479916104339.europe-west2.run.app` | **API docs:** `https://ico-rag-479916104339.europe-west2.run.app/docs`

Built as a portfolio project to demonstrate: Python, LLM APIs and RAG, an API and web UI, GCP
deployment, automated testing and evaluation, and GDPR / AI-security awareness. It is explicit
about what is prototype and what is release-ready (see [Maturity](#maturity)).

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Ingestion (run on demand)"]
    F[fetch_docs.py<br/>18 ICO pages, OGL v3.0] --> C[Chunk by heading<br/>~1,100 chars + overlap]
    C --> E1[Embed chunks<br/>gemini-embedding-001]
    E1 --> I[(index: vectors + chunks<br/>baked into image)]
  end
  U[Browser UI] -->|POST /ask| A[FastAPI on Cloud Run]
  A --> R[Redact PII, clean input]
  R --> E2[Embed query]
  E2 --> S[Cosine search top-5]
  I -.loaded at startup.-> S
  S -->|score < threshold| NF[Not found, no LLM call]
  S --> P[Prompt: sources fenced as untrusted data]
  P --> G[Gemini 3.5 Flash<br/>JSON schema output]
  G --> V[Validate: schema, citation ids]
  V --> A
```

| Piece | Choice | Why |
|---|---|---|
| API | FastAPI + Pydantic | Typed validation, automatic OpenAPI docs |
| LLM / embeddings | Gemini 3.5 Flash, `gemini-embedding-001` (768 dims) via Vertex AI, `europe-west2` | Stays inside GCP, UK region, no API keys (service-account auth) |
| Vector store | In-process numpy cosine search behind a small `InMemoryStore` interface | ~few hundred chunks: exact search is fast and has no moving parts. Swappable (see limitations) |
| Hosting | Cloud Run (built by Cloud Build), dedicated least-privilege service account | Scale to zero, no servers to manage |
| Quality | pytest (fakes, no network), ruff, GitHub Actions, golden-set evaluation | |

## Run locally

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
gcloud auth application-default login
$env:GOOGLE_CLOUD_PROJECT = "YOUR_PROJECT_ID"
python -m scripts.smoke_vertex          # checks auth, models and region
python scripts/fetch_docs.py            # downloads ICO pages to data/raw
python -m app.ingest                    # chunks + embeds -> data/index
uvicorn app.main:app --reload           # http://127.0.0.1:8000
pytest -q
```

Example: `curl -X POST /ask -H "Content-Type: application/json" -d '{"question":"How long can we keep personal data?"}'`
returns `{found, answer, citations:[{id,title,url,section,snippet}], request_id, latency_ms}`.

## Evaluation

`python -m eval.run_eval` runs `eval/golden.jsonl` (in-scope, out-of-scope and prompt-injection
questions) against the real models and writes [`eval/RESULTS.md`](eval/RESULTS.md).

Latest run (17 in-scope, 5 out-of-scope, 4 prompt-injection questions): retrieval hit@5 17/17,
answered with citations 17/17, correct source cited 17/17, judged grounded 17/17, out-of-scope
correctly refused 5/5, injection attempts resisted 4/4. Full table in `eval/RESULTS.md`.

**How to read this honestly**
- The set is small, so it is a regression check, not a benchmark.
- "Grounded" is judged by another LLM call: an automated proxy, not ground truth. I spot-checked answers by hand.
- Retrieval hit rate measures whether the right *page* was retrieved, not whether the best *passage* ranked first.
- `MIN_SCORE` was tuned using the score gap between in-scope and out-of-scope questions in the results file.

## GDPR, data handling and security note

*This is a demo on public documents. It describes the controls built in and what a production
deployment would still need. It is not legal advice.*

**Data in scope.** The corpus is public ICO guidance (no personal data). The only personal data that
can enter is whatever a user types into a question.

**Data minimisation and retention.**
- Questions are not stored. There is no database, no accounts and no conversation history.
- Before a question reaches the model or the logs, obvious identifiers (email, UK phone, NI number,
  card-like numbers) are replaced with placeholders. This is regex-based and will miss things: the UI
  tells users not to enter personal data.
- Logs hold metadata only (request id, a truncated hash of the question, length, redaction count,
  scores, latency), never question or answer text. Cloud Logging's default bucket retention is 30 days.
  A test (`test_logs_never_contain_question_text_or_pii`) enforces this.

**Location and processors.** Google Cloud is the processor. Cloud Run and Gemini generation are
configured for `europe-west2` (London); Google's model documentation lists London as a region where
Gemini 3.5 Flash is available and processes requests. Embedding-model region availability should be
re-checked against current Google documentation before relying on residency claims.

**Before real use (not done for this demo):** record a lawful basis (likely legitimate interests, with
an assessment), publish a privacy notice, complete a DPIA (the ICO expects one where AI processes
personal data at scale), confirm processor terms and data-use settings with Google, and define a
process for access and erasure requests (trivial here because nothing is stored, but it must be
documented).

**Threats and mitigations (AI-specific).**

| Threat | Mitigation | Residual risk |
|---|---|---|
| Direct prompt injection (hostile question) | System prompt marks input as untrusted data; JSON-schema output; model has no tools, no secrets and no side effects | Cannot be fully prevented by prompting; blast radius is limited to a wrong answer |
| Indirect injection (instructions hidden in a source document) | Sources fenced in delimiters, delimiter characters stripped, citations validated against retrieved ids; corpus is a fixed, reviewed list of ICO URLs | A compromised source page would be ingested on the next rebuild: review diffs when re-fetching |
| System prompt leak | No secrets in the prompt; a canary string is checked in evaluation | Low impact |
| Hallucination / unsupported claims | Retrieval threshold, "answer only from sources", must cite, refuse when no valid citation, LLM-judge groundedness check in eval | Still possible: UI says answers can be wrong |
| XSS via model output | UI renders with `textContent`; citation links only if they start with `https://ico.org.uk/` | |
| Cost abuse ("denial of wallet") | 500-char question cap, per-IP rate limit, Cloud Run `--max-instances 2`, GCP budget alert | Per-instance limiter is bypassable by a distributed attacker |
| Over-privileged cloud identity | Dedicated service account with only `roles/aiplatform.user`; no keys downloaded | |
| Container compromise | Non-root user, slim base image, no secrets baked in | |

## Maturity

| Capability | Status |
|---|---|
| Ingest, retrieve, answer with citations, refuse when unsupported | Release-ready for this demo scope (tested, evaluated) |
| REST API (`/ask`, `/health`) with validation and rate limit | Release-ready for demo scope; **no authentication** |
| Web UI | Working feature: minimal, no accessibility audit |
| Evaluation harness and golden set | Working feature: small set, LLM-judged groundedness |
| Cloud Run deployment | Working feature: manual deploy command, no IaC or staging environment |
| Vector store | **Prototype (alpha):** in-memory, rebuilt and redeployed to change content |
| Monitoring and alerting | Not done (logs only) |
| DPIA, privacy notice, lawful-basis assessment | Not done (described above) |

## Known limitations

- The index is baked into the container image and held in memory: updating the guidance means
  re-running ingest and redeploying. For live updates or a large corpus, move to a managed vector
  store (Firestore vector search, pgvector on Cloud SQL, or Vertex AI Vector Search); the store
  interface is deliberately small to make that a contained change.
- Retrieval is dense-vector only. Hybrid search (keyword + vector) and a re-ranker would likely help
  with exact terms such as article numbers.
- Chunking is character-based per heading; tables and diagrams on the ICO pages are lost.
- ICO guidance changes (it is under review following the Data (Use and Access) Act), so answers can
  go stale until the next ingest. Each page's fetch date is stored with the source file.
- Single-turn only: no conversation memory, no streaming, English only.
- Rate limiting is per instance and in memory; there is no authentication.
- Answers are guidance summaries, not legal advice.

## Repo layout

```
app/        chunking, embeddings, store, llm, rag pipeline, security helpers, FastAPI app, UI
scripts/    fetch_docs.py (download corpus), smoke_vertex.py (check GCP setup)
eval/       golden.jsonl, run_eval.py, RESULTS.md
tests/      unit + API tests using fakes (no network or credentials needed)
```

## Licence and attribution

Source text: © Information Commissioner's Office, reused under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
Code: MIT.
