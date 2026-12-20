# Agent Orchestration System

**🚀 Live Demo:** [https://agent-orchestration-system-9rbs.onrender.com](https://agent-orchestration-system-9rbs.onrender.com) · 65 tests passing
>
> Free-tier hosting: first load may take ~30–60s to wake. Runs in mock/local mode until the owner adds Gemini/Groq API keys in Render.

A supervisor-led multi-agent system: a **Supervisor** plans each goal and
delegates to specialist agents — **Researcher, Analyst/Coder, Writer,
Reviewer** — with real tool use, persistent memory, a human-in-the-loop
(HITL) escalation gate, per-run token/cost budgets, retries, and a complete
auditable run trace. **Gemini is the primary LLM and Groq the live
fallback** (env keys); OpenAI/Anthropic are optional extra fallbacks, and
with no keys it runs fully offline on a deterministic mock LLM.

![stack](https://img.shields.io/badge/Python-FastAPI-ffb02e) ![tests](https://img.shields.io/badge/tests-65%20passing-ff6b4a)

## Architecture

```mermaid
flowchart TD
    U[User / React ops console] -->|POST /runs| API[FastAPI]
    API --> Q[Task queue<br/>in-process asyncio<br/>Redis + Celery optional]
    Q --> S{Supervisor<br/>plan · route · budget}
    S -->|delegate| R[Researcher<br/>kb_search · web_search stub]
    S -->|delegate| A[Analyst / Coder<br/>calculator · note]
    R --> M[(Persistent memory<br/>SQLite episodic +<br/>semantic TF-IDF recall)]
    A --> M
    S --> G{HITL gate<br/>risk / low confidence /<br/>approval required}
    G -->|pause| H[Human: approve /<br/>edit / reject]
    H -->|approve| W[Writer<br/>draft · note tool]
    H -->|reject| X[Run rejected]
    G -->|pass| W
    W --> V[Reviewer<br/>groundedness check]
    V --> S
    S -->|completed| M
    S -.->|env keys| LLM[Gemini primary · Groq fallback<br/>OpenAI/Anthropic optional · mock if no keys]
```

### Honest LangGraph note
The orchestration is implemented as an explicit, dependency-free graph
state machine (`app/orchestration.py`) with the same shape as a LangGraph
graph: nodes = agents + HITL gate, conditional edges = supervisor routing
(`plan()`), state = the run dict, checkpoint = persisted run + episodic
memory. **LangGraph is not claimed as a runtime dependency in this build** —
that keeps it runnable/testable anywhere with zero heavy installs. Porting
means wrapping each `_step_*` as a node function; the state schema is unchanged.

## Agent roles

| Agent | Responsibility | Tools |
|---|---|---|
| Supervisor | Plans, routes, enforces budget, owns HITL gate + trace | — |
| Researcher | Retrieves evidence, sets research confidence | `kb_search` (seeded docs), `web_search` (labelled stub) |
| Analyst/Coder | Calculations, data reasoning, code breakdowns | `calculator` (AST-whitelisted, no `eval`), `note` |
| Writer | Drafts final report from evidence | `note` → semantic memory |
| Reviewer | Groundedness check before completion | — |

Routing examples: a pure calculation (`calculate 15% of 2400`) routes
Analyst → Reviewer only; a research report routes Researcher → (Analyst if
numeric) → Writer → Reviewer.

## Memory design
- **Episodic** (SQLite): every goal, agent output, and human decision, per run.
- **Semantic** (SQLite + TF-IDF cosine recall): notes and completed-run
  outcomes; later runs recall relevant memories during research.
- Production mapping: PostgreSQL for the store, ChromaDB embeddings for
  recall — the `MemoryStore` interface stays the same (compose profile included).

## Human-in-the-loop
Before the Writer commits, the supervisor pauses the run
(`awaiting_approval`) when: a risky keyword appears (deploy/publish/delete/
payment/production…), research confidence < threshold (default 0.5), or
`require_approval=true`. The human can **approve**, **approve with an edited
goal/instruction**, or **reject** — all recorded in the trace and episodic memory.

## Budgets, retries, trace
Each step accounts estimated tokens and mock-priced cost; exceeding
`max_tokens`/`max_cost_usd` stops the run as `budget_exceeded`. Failed steps
retry twice (try a goal containing "flaky" to see a recovered retry). Every
delegation, tool call, state transition and human decision lands in the
ordered run trace.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..   # build the UI once
uvicorn app.main:app --reload --port 8000
# open http://localhost:8000  (React ops console, served from frontend/dist)
# API docs at http://localhost:8000/docs
```

Docker: `docker compose up --build` (add `--profile prod` for Redis + PostgreSQL).
Render: `render.yaml` Blueprint (Docker web service, free plan, Singapore,
`/health` check) — set `GEMINI_API_KEY` + `GROQ_API_KEY` (and `ADMIN_TOKEN`)
in the Render dashboard; they are `sync: false`, never committed.

### Environment variables

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | **Primary LLM** (Gemini). Set in Render dashboard / `.env`. |
| `GEMINI_MODEL` | Gemini model, default `gemini-2.0-flash`. |
| `GROQ_API_KEY` | **Fallback LLM** (Groq) — used if Gemini is unset or fails. |
| `GROQ_MODEL` | Groq model, default `llama-3.3-70b-versatile`. |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | Optional extra fallback (default `gpt-4o-mini`). |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | Optional extra fallback (default `claude-sonnet-4-5`). |
| `ADMIN_TOKEN` | If set, HITL approve/reject + memory writes require `X-Admin-Token`; if unset, HITL demo mode (open). |
| `APP_ENV=production` | Disables `/docs` + OpenAPI, enables HSTS (set in `render.yaml`). |
| `PORT` | Listen port (Render injects it; Dockerfile defaults to 8000). |
| `MEMORY_DB_PATH` | SQLite memory path (default `data/memory.db`). |

Provider order: Gemini → Groq → OpenAI → Anthropic → deterministic mock.
A provider failure falls through to the next configured provider, then the
mock; keys are never logged or returned, and `/health` reports only the
active provider name (`gemini` / `groq` / … / `mock-deterministic`).
Optional Celery worker: `pip install celery redis`
then `celery -A app.celery_app worker --loglevel=info` (importing the module
never breaks the app when Celery/Redis are absent).

## Frontend (React Bits components)

The UI is a Vite + React ops console in `frontend/`, built from real
**React Bits** components copied from the downloaded registry into
`frontend/src/components/reactbits/` — not a hand-rolled layout:

| Component | Used for |
|---|---|
| Aurora | Animated WebGL background band behind the agent status row |
| SpotlightCard | Agent status nodes + console panels (pointer spotlight) |
| AnimatedList | Live run trace timeline |
| ShinyText | Animated heading accent |
| ClickSpark | Click feedback across the console |

Goal launch, agent status, budget meter, HITL approve/edit/reject
(admin token prompted on 401, kept only in `sessionStorage`), memory
search, and a standalone simulation fallback when no backend is reachable
are all wired to the same API. All goal/trace/memory text renders as
React text children — no `dangerouslySetInnerHTML` anywhere.

License/attribution: React Bits is MIT + Commons Clause (use as part of
an application, do not redistribute the components themselves) — see
`frontend/ATTRIBUTION.md` and `frontend/LICENSE-react-bits.md`.
The downloaded Impeccable detector was run over the frontend source
(1 overused-font finding, fixed; rescan clean on its regex rules).

```bash
cd frontend
npm install
npm run build     # -> frontend/dist, served same-origin by FastAPI at /
npm run dev       # optional: Vite dev server, proxies API to :8000
```

Docker builds the frontend in a Node stage and copies only `dist` into
the non-root Python image.

## API / curl examples

```bash
curl localhost:8000/health
curl localhost:8000/agents

# End-to-end run (research + calculation + report)
curl -X POST localhost:8000/runs -H 'Content-Type: application/json' \
  -d '{"goal":"Research RAG hybrid search, calculate 15% of 2400, and write a report"}'

# Risky goal -> pauses at the HITL gate
curl -X POST localhost:8000/runs -H 'Content-Type: application/json' \
  -d '{"goal":"Research agent memory and publish the report to production"}'
curl -X POST localhost:8000/runs/<id>/approve -H 'Content-Type: application/json' \
  -d '{"edited_instruction":"keep it concise"}'
curl -X POST localhost:8000/runs/<id>/reject -H 'Content-Type: application/json' \
  -d '{"reason":"not ready"}'

curl localhost:8000/runs
curl localhost:8000/runs/<id>
curl 'localhost:8000/memory?q=hybrid+retrieval'
curl -X POST localhost:8000/memory -H 'Content-Type: application/json' \
  -d '{"content":"Supervisor delegation keeps agents focused"}'
```

## Tests
```bash
pip install pytest httpx
pytest -q   # 65 passed
```
Coverage: supervisor routing, calculator safety (injection rejected),
KB search, honest web stub, tool-use traces, memory persistence + TF-IDF
recall across restarts, HITL pause/approve/edit/reject/low-confidence,
budget stop, retry recovery, trace completeness, end-to-end run, API lifecycle,
Gemini/Groq request shape + auth + parsing + failure fall-through to the next
provider/mock with no key leakage, plus security regressions (below).

## Security hardening
- **Calculator:** AST whitelist with magnitude/exponent/node/depth caps —
  `9**9**9`-style DoS, dunder/attribute access and division-by-zero are
  rejected before evaluation; unknown names are rejected, not stripped.
- **HITL:** gate also covers writer-less (pure-calculation) plans, per-run
  lock makes double-approve races impossible (exactly one wins, rest get
  409), illegal state transitions raise, and every approve/reject/edit is
  written to an append-only audit table in SQLite.
- **Auth:** set `ADMIN_TOKEN` and approve/reject + memory writes require
  `X-Admin-Token` (constant-time compare; frontend prompts on 401, token in
  sessionStorage only). Without it the app is in documented **demo mode** —
  never expose that publicly. `APP_ENV=production` disables `/docs`, adds HSTS.
- **Abuse limits:** goal/memory/body size caps (64 KB), validated budgets
  (tokens ≤ 20k, cost ≤ $1), per-IP rate limits, bounded run queue with
  429 backpressure, bounded run/trace/memory storage with pruning,
  per-step + per-run timeouts, non-retryable error classes.
- **Web:** CSP + `nosniff`/`DENY` framing/referrer/permissions headers,
  same-origin by default (CORS only for `CORS_ORIGINS` listed), built
  React assets served same-origin under `script-src 'self'` (no inline
  scripts), frontend renders all user/memory/trace text as React text
  children (no `dangerouslySetInnerHTML`), generic 500s and sanitised trace errors (no paths or
  provider internals leaked), `/health` does not disclose the DB path.
- **Data/LLM:** parameterised SQL everywhere, memory content/source caps,
  prompt-injection delimiters around goal/evidence, fixed provider URLs
  (no SSRF surface), LLM timeout + response-size caps, output truncation.
- **Docker:** non-root user, healthcheck, read-only FS, `cap_drop: ALL`,
  `no-new-privileges`, memory/PID limits, localhost-bound ports, Postgres
  password required from env (no hardcoded credential).

## Honest limitations
- With no provider keys the mock LLM composes answers from retrieved
  evidence — it demonstrates the orchestration, not frontier-model quality.
  Gemini (primary) / Groq (fallback) are env-gated; provider failure falls
  through to the next provider, then the mock.
- `web_search` is a labelled stub (returns no fabricated results); wire a
  real provider to enable it. KB is 6 seeded documents.
- Memory recall is TF-IDF, not embeddings; queue is in-process by default.
  PostgreSQL/ChromaDB/Redis+Celery are documented optional adapters.
- Runs are held in process memory (memory store itself persists in SQLite);
  a multi-instance deployment needs the PostgreSQL adapter.
- Risk detection is keyword-based; production needs a policy classifier.
- Rate limiting is in-process (per instance); multi-instance deployments
  need a gateway/Redis limiter. Step timeouts abandon the worker thread
  (Python cannot kill threads) — the run fails safely and trace writes are
  lock-guarded, but a hung provider call may linger until its own timeout.

## Resume bullets (accurate to this build)
- Built a supervisor-led multi-agent orchestration system (FastAPI/Python)
  delegating to Researcher, Analyst/Coder, Writer and Reviewer agents with
  tool use (safe AST calculator, knowledge-base search, note tool), an
  explicit graph state machine, retries, and per-run token/cost budgets.
- Implemented persistent episodic + semantic memory (SQLite with TF-IDF
  recall) so completed runs are recalled by later runs, plus a
  human-in-the-loop gate that pauses risky/low-confidence runs for
  approve/edit/reject via API.
- Shipped a React ops-console frontend built from React Bits components
  (Aurora, SpotlightCard, AnimatedList, ShinyText, ClickSpark) with agent
  status, live run timeline, memory search and HITL controls; 65 pytest tests covering routing,
  tools, memory, HITL, budgets, end-to-end runs and security regressions
  (calculator DoS, double-approve race, admin-token auth, XSS-safe rendering,
  rate/body limits); hardened non-root Docker + Compose included.

## Interview talking points
- **Why a supervisor?** Single-agent demos tangle planning with execution;
  delegation keeps prompts focused, makes each step traceable, and gives one
  place to enforce budgets and escalation.
- **HITL design:** gate *before* the committing step (Writer), with three
  triggers (risk, confidence, explicit) and edit-on-approve — not just yes/no.
- **Memory split:** episodic = audit log of what happened; semantic =
  recallable knowledge. TF-IDF first, embeddings when scale demands it.
- **Failure handling:** bounded retries, budget stops, Gemini → Groq →
  OpenAI/Anthropic → mock provider fall-through, honest stubs instead of
  fabricated tool results.
- **Scaling path:** in-process queue → Redis+Celery; SQLite → PostgreSQL;
  TF-IDF → ChromaDB; state machine → LangGraph nodes, same state schema.
