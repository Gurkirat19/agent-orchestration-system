"""FastAPI entrypoint. Run: uvicorn app.main:app --reload --port 8000

Security model:
- Demo mode (default, no ADMIN_TOKEN): HITL approve/reject and memory writes
  are open so the local demo works with zero setup. NEVER expose demo mode
  publicly.
- Set ADMIN_TOKEN=<strong secret> and those endpoints require header
  X-Admin-Token (constant-time compared). The frontend prompts for it on 401
  and keeps it only in sessionStorage.
- Per-IP rate limits, 64 KB body cap, security headers/CSP, restrictive CORS
  (only origins listed in CORS_ORIGINS), generic 500s (no error leakage).
"""
from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .memory import MemoryStore
from .orchestration import AGENTS, Orchestrator
from .queue import InProcessQueue, QueueFull
from .tools import TOOL_REGISTRY

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = ROOT / "frontend" / "dist"
FRONTEND = FRONTEND_DIST / "index.html"
PRODUCTION = os.getenv("APP_ENV", "").lower() == "production"

app = FastAPI(title="Agent Orchestration System", version="1.1.0",
              description="Supervisor-led multi-agent system with tool use, "
                          "persistent memory and human-in-the-loop escalation.",
              docs_url=None if PRODUCTION else "/docs",
              openapi_url=None if PRODUCTION else "/openapi.json")
orchestrator = Orchestrator(memory=MemoryStore(
    os.getenv("MEMORY_DB_PATH", str(ROOT / "data" / "memory.db"))))
task_queue = InProcessQueue(orchestrator)

_cors = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if _cors:  # same-origin by default; never wildcard-with-credentials
    app.add_middleware(CORSMiddleware, allow_origins=_cors,
                       allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-Admin-Token"])

MAX_BODY_BYTES = 65_536
CSP = ("default-src 'self'; script-src 'self'; "
       "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
       "form-action 'self'")


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
        return JSONResponse({"detail": "request body too large"}, status_code=413)
    response = await call_next(request)
    response.headers.update({
        "Content-Security-Policy": CSP,
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        "Cache-Control": "no-store",
    })
    if PRODUCTION:
        response.headers["Strict-Transport-Security"] = \
            "max-age=31536000; includeSubDomains"
    return response


@app.exception_handler(Exception)
async def unhandled(_request: Request, _exc: Exception):
    return JSONResponse({"detail": "internal error"}, status_code=500)


class RateLimiter:
    """Sliding-window per-IP limiter (single-process; use a gateway/Redis
    limiter for multi-instance deployments)."""

    def __init__(self):
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window: float = 60.0) -> None:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and hits[0] <= now - window:
                hits.popleft()
            if len(hits) >= limit:
                raise HTTPException(429, "rate limit exceeded; retry later")
            hits.append(now)
            if len(self._hits) > 10_000:  # bound limiter memory too
                self._hits = defaultdict(deque, {key: hits})


limiter = RateLimiter()


def rate_limit(request: Request, bucket: str, limit_env: str, default: int):
    ip = request.client.host if request.client else "unknown"
    limiter.check(f"{bucket}:{ip}",
                  max(1, int(os.getenv(limit_env, str(default)))))


def require_admin(x_admin_token: str | None) -> None:
    expected = os.getenv("ADMIN_TOKEN", "")
    if not expected:
        return  # documented demo mode
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(401, "admin token required")


class RunRequest(BaseModel):
    goal: str = Field(min_length=3, max_length=2000,
                      examples=["Research RAG hybrid search and write a report"])
    max_tokens: int = Field(default=4000, ge=1, le=20_000)
    max_cost_usd: float = Field(default=0.05, gt=0, le=1.0)
    require_approval: bool = False
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    background: bool = False


class ApproveRequest(BaseModel):
    edited_goal: str | None = Field(default=None, max_length=2000)
    edited_instruction: str | None = Field(default=None, max_length=2000)


class RejectRequest(BaseModel):
    reason: str = Field(default="", max_length=500)


class MemoryRequest(BaseModel):
    content: str = Field(min_length=3, max_length=4000)
    source: str = Field(default="manual", max_length=80,
                        pattern=r"^[A-Za-z0-9:_.\- ]+$")


@app.get("/health")
def health():
    return {"status": "ok", "service": "agent-orchestration-system",
            "llm": orchestrator.llm.name, "agents": [a["name"] for a in AGENTS],
            "auth_mode": "admin-token" if os.getenv("ADMIN_TOKEN") else "demo",
            "memory": orchestrator.memory.stats(), "queue": task_queue.stats()}


@app.get("/agents")
def agents():
    return {"agents": AGENTS, "tools": TOOL_REGISTRY}


@app.post("/runs", status_code=201)
async def create_run(req: RunRequest, request: Request):
    rate_limit(request, "runs", "RATE_LIMIT_RUNS_PER_MIN", 30)
    kwargs = req.model_dump(exclude={"background"})
    try:
        if req.background:
            return await task_queue.submit(**kwargs)
        return orchestrator.create_run(**kwargs)
    except QueueFull as exc:
        raise HTTPException(429, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@app.get("/runs")
def list_runs(limit: int = Query(default=50, ge=1, le=100)):
    return {"runs": orchestrator.list_runs(limit=limit)}


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    try:
        return orchestrator.get_run(run_id[:64])
    except KeyError:
        raise HTTPException(404, "run not found") from None


@app.post("/runs/{run_id}/approve")
def approve(run_id: str, request: Request, req: ApproveRequest | None = None,
            x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    rate_limit(request, "hitl", "RATE_LIMIT_HITL_PER_MIN", 60)
    req = req or ApproveRequest()
    try:
        return orchestrator.approve(run_id[:64], req.edited_goal,
                                    req.edited_instruction)
    except KeyError:
        raise HTTPException(404, "run not found") from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


@app.post("/runs/{run_id}/reject")
def reject(run_id: str, request: Request, req: RejectRequest | None = None,
           x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    rate_limit(request, "hitl", "RATE_LIMIT_HITL_PER_MIN", 60)
    req = req or RejectRequest()
    try:
        return orchestrator.reject(run_id[:64], req.reason)
    except KeyError:
        raise HTTPException(404, "run not found") from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


@app.get("/memory")
def memory(q: str | None = Query(default=None, max_length=500)):
    store = orchestrator.memory
    return {"stats": store.stats(), "episodic": store.episodic(limit=30),
            "semantic": store.semantic_all(limit=30),
            "recall": store.recall(q) if q else []}


@app.post("/memory", status_code=201)
def add_memory(req: MemoryRequest, request: Request,
               x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    rate_limit(request, "memory", "RATE_LIMIT_MEMORY_PER_MIN", 30)
    mid = orchestrator.memory.add_semantic(req.content, source=req.source)
    return {"id": mid, "content": req.content, "source": req.source}


# Built React frontend (frontend/dist, React Bits components). Assets are
# same-origin hashed files; StaticFiles rejects path traversal. If dist is
# absent (backend-only checkout) the API still runs and / explains itself.
if (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"),
              name="assets")


@app.get("/")
def index():
    if FRONTEND.exists():
        return FileResponse(FRONTEND, media_type="text/html")
    return {"service": "agent-orchestration-system",
            "frontend": "not built; run: cd frontend && npm install && npm run build",
            "docs": "/docs"}
