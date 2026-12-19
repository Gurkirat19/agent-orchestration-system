"""Regression tests for the 2026-12-18 security/bug hardening pass."""
import pathlib
import asyncio
import os
import threading

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.memory import MemoryStore
from app.orchestration import Orchestrator
from app.queue import InProcessQueue, QueueFull
from app.tools import calculator

client = TestClient(app)


@pytest.fixture()
def orch(tmp_path):
    return Orchestrator(memory=MemoryStore(str(tmp_path / "mem.db")))


# --- calculator DoS / bypass ------------------------------------------------
@pytest.mark.parametrize("expr", [
    "9**9**9", "10**100000", "2**64", "999999999*999999999", "1/0", "5%0",
    "__import__('os').system('id')", "().__class__.__bases__", "open('/etc/passwd')",
    "sqrt(-1)", "round(1.5, 99)", "min()", "1+" * 150 + "1", "9" * 300,
])
def test_calculator_rejects_dos_and_bypass(expr):
    assert calculator(expr)["ok"] is False


def test_calculator_still_correct():
    assert calculator("15% of 2,400")["result"] == 360
    assert calculator("min(3,1,2)")["result"] == 1
    assert calculator("round(1.234,2)")["result"] == 1.23


# --- HITL bypass / race / audit ---------------------------------------------
def test_pure_calc_require_approval_cannot_bypass_gate(orch):
    run = orch.create_run("calculate 15% of 2400", require_approval=True)
    assert run["status"] == "awaiting_approval"
    assert orch.approve(run["id"])["status"] == "completed"


def test_double_approve_race_only_one_wins(orch):
    run = orch.create_run("Research RAG and write a report", require_approval=True)
    results = []

    def attempt():
        try:
            results.append(orch.approve(run["id"])["status"])
        except ValueError:
            results.append("conflict")

    threads = [threading.Thread(target=attempt) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count("completed") == 1
    assert results.count("conflict") == 3


def test_approve_after_reject_and_audit_log(orch):
    run = orch.create_run("Research RAG and write a report", require_approval=True)
    orch.reject(run["id"], reason="no")
    with pytest.raises(ValueError):
        orch.approve(run["id"])
    audit = orch.memory.audit_log(run["id"])
    assert audit and audit[-1]["action"] == "reject"


def test_illegal_transition_raises(orch):
    run = orch.create_run("Research RAG hybrid search and write a report")
    internal = orch.runs[run["id"]]
    with pytest.raises(ValueError):
        orch._transition(internal, "running")  # completed -> running


# --- validation / budget / caps ----------------------------------------------
def test_oversized_goal_and_bad_budgets_rejected(orch):
    with pytest.raises(ValueError):
        orch.create_run("x" * 2001)
    with pytest.raises(ValueError):
        orch.create_run("Research RAG report", max_tokens=10**9)
    with pytest.raises(ValueError):
        orch.create_run("Research RAG report", max_cost_usd=-1)
    with pytest.raises(ValueError):
        orch.create_run("Research RAG report", confidence_threshold=2)


def test_api_validation_limits():
    assert client.post("/runs", json={"goal": "x" * 2001}).status_code == 422
    assert client.post("/runs", json={
        "goal": "Research RAG report", "max_tokens": 999999}).status_code == 422
    assert client.post("/memory", json={"content": "y" * 4001}).status_code == 422
    assert client.get("/runs", params={"limit": 10000}).status_code == 422


def test_step_timeout_fails_run_not_hangs(orch, monkeypatch):
    monkeypatch.setenv("STEP_TIMEOUT_SECONDS", "1")
    orch.llm.generate = lambda *a: __import__("time").sleep(3) or "late"
    run = orch.create_run("Research RAG hybrid search and write a report")
    assert run["status"] == "failed"
    assert any(t["type"] == "step_failed" for t in run["trace"])


# --- auth ---------------------------------------------------------------------
def test_admin_token_gate(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-secret-token")
    run = client.post("/runs", json={
        "goal": "Research RAG and write a report",
        "require_approval": True}).json()
    assert client.post(f"/runs/{run['id']}/approve", json={}).status_code == 401
    assert client.post(f"/runs/{run['id']}/approve", json={},
                       headers={"X-Admin-Token": "wrong"}).status_code == 401
    ok = client.post(f"/runs/{run['id']}/approve", json={},
                     headers={"X-Admin-Token": "test-secret-token"})
    assert ok.status_code == 200 and ok.json()["status"] == "completed"
    assert client.post("/memory", json={
        "content": "poison attempt content"}).status_code == 401


# --- XSS payload handling ------------------------------------------------------
def test_xss_payload_stored_as_inert_data_and_frontend_uses_textcontent():
    payload = "<script>alert(1)</script><img src=x onerror=alert(2)>"
    r = client.post("/runs", json={
        "goal": f"Research RAG {payload} and write a report"})
    assert r.status_code == 201
    # React frontend: goal/trace/memory render as React text children,
    # never dangerouslySetInnerHTML. Check the shipped source + page shell.
    src = (pathlib.Path(__file__).parent.parent / "frontend" / "src"
           / "App.jsx").read_text()
    assert "dangerouslySetInnerHTML" not in src
    assert "innerHTML" not in src
    page = client.get("/")
    assert page.status_code == 200 and "Orchestration" in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert "script-src 'unsafe-inline'" not in \
        page.headers["content-security-policy"]


def test_security_headers_and_no_db_path_leak():
    r = client.get("/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert "db_path" not in r.text


def test_oversized_body_rejected():
    r = client.post("/runs", content=b'{"goal":"' + b"x" * 70_000 + b'"}',
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 413


# --- queue backpressure / memory caps ------------------------------------------
def test_bounded_queue_raises_when_full(orch):
    async def scenario():
        q = InProcessQueue(orch, maxsize=1)
        q.queue.put_nowait({"goal": "Research RAG report"})  # fill it
        with pytest.raises(QueueFull):
            await q.submit(goal="Research RAG report")
    asyncio.run(scenario())


def test_memory_limits_clamped_and_content_capped(tmp_path):
    store = MemoryStore(str(tmp_path / "m.db"))
    store.add_semantic("z" * 9000, source="s" * 200)
    row = store.semantic_all(limit=-1)[0]  # LIMIT -1 must not dump all
    assert len(row["content"]) == 4000 and len(row["source"]) == 80
    assert store.recall("z" * 5000, top_k=999) is not None
    assert "db_path" not in store.stats()
