import pytest

from app.memory import MemoryStore
from app.orchestration import Orchestrator
from app.tools import calculator, kb_search, web_search_stub


@pytest.fixture()
def orch(tmp_path):
    return Orchestrator(memory=MemoryStore(str(tmp_path / "mem.db")))


# --- supervisor routing ---------------------------------------------------
def test_routing_pure_calculation_skips_research_and_writer():
    assert Orchestrator.plan("calculate 15% of 2400") == ["analyst", "reviewer"]


def test_routing_research_report_full_pipeline():
    plan = Orchestrator.plan("Research RAG hybrid search and write a report")
    assert plan[0] == "researcher" and plan[-2:] == ["writer", "reviewer"]


def test_routing_numeric_goal_adds_analyst():
    plan = Orchestrator.plan("Research LLM cost budgets, calculate 20% of 5000, write a report")
    assert "analyst" in plan and plan.index("analyst") < plan.index("writer")


# --- tools ----------------------------------------------------------------
def test_calculator_percent_and_arithmetic():
    assert calculator("15% of 2400")["result"] == 360
    assert calculator("2 + 3 * 4")["result"] == 14


def test_calculator_rejects_code_injection():
    assert calculator("__import__('os').system('id')")["ok"] is False


def test_kb_search_finds_seeded_doc():
    hits = kb_search("hybrid retrieval BM25 reranking")["hits"]
    assert hits and hits[0]["id"] == "doc-rag"


def test_web_search_is_honest_stub():
    out = web_search_stub("anything")
    assert out["stub"] is True and out["hits"] == []


def test_tool_use_recorded_in_trace(orch):
    run = orch.create_run("Research RAG hybrid search, calculate 15% of 2400, write a report")
    tools = [t for t in run["trace"] if t["type"] == "tool_call"]
    assert any("kb_search" in t["message"] for t in tools)
    assert any("calculator" in t["message"] for t in tools)
    assert "360" in run["outputs"]["analyst"]


# --- memory ---------------------------------------------------------------
def test_memory_persistence_and_recall(tmp_path):
    path = str(tmp_path / "mem.db")
    store = MemoryStore(path)
    store.add_semantic("Hybrid retrieval combines BM25 with dense vectors", source="test")
    store.add_episodic("run1", "researcher", "found evidence")
    reopened = MemoryStore(path)  # survives restart
    recalled = reopened.recall("BM25 dense hybrid retrieval")
    assert recalled and "BM25" in recalled[0]["content"]
    assert reopened.episodic("run1")[0]["content"] == "found evidence"


def test_completed_run_writes_recallable_memory(orch):
    orch.create_run("Research agent memory design and write a report")
    recalled = orch.memory.recall("agent memory episodic semantic")
    assert recalled


# --- HITL -----------------------------------------------------------------
def test_hitl_risky_goal_pauses_then_approve_completes(orch):
    run = orch.create_run("Research agent memory and publish the report to production")
    assert run["status"] == "awaiting_approval"
    assert run["pending_action"]["reason"]
    done = orch.approve(run["id"])
    assert done["status"] == "completed" and done["result"]


def test_hitl_reject_stops_run(orch):
    run = orch.create_run("Research RAG and write a report", require_approval=True)
    assert run["status"] == "awaiting_approval"
    rejected = orch.reject(run["id"], reason="not ready")
    assert rejected["status"] == "rejected"
    assert any(t["type"] == "hitl_reject" for t in rejected["trace"])


def test_hitl_edit_on_approve(orch):
    run = orch.create_run("Research RAG and write a report", require_approval=True)
    done = orch.approve(run["id"], edited_instruction="keep it to one page")
    assert done["status"] == "completed"
    assert "one page" in done["goal"]
    assert any(t["type"] == "hitl_edit" for t in done["trace"])


def test_hitl_low_confidence_pauses(orch):
    run = orch.create_run("Research quantum chromodynamics lattice gauge theory and write a report")
    assert run["status"] == "awaiting_approval"
    assert "confidence" in run["pending_action"]["reason"]


def test_approve_non_paused_run_raises(orch):
    run = orch.create_run("Research RAG hybrid search and write a report")
    with pytest.raises(ValueError):
        orch.approve(run["id"])


# --- budget / retries / trace ---------------------------------------------
def test_budget_stop(orch):
    run = orch.create_run("Research RAG hybrid search and write a detailed report",
                          max_tokens=10)
    assert run["status"] == "budget_exceeded"
    assert any(t["type"] == "budget_stop" for t in run["trace"])


def test_retry_recovers_from_transient_failure(orch):
    run = orch.create_run("Research flaky RAG hybrid search and write a report")
    assert run["status"] == "completed"
    assert any(t["type"] == "step_retry" for t in run["trace"])


def test_trace_completeness_and_state_machine(orch):
    run = orch.create_run("Research RAG hybrid search and write a report")
    types = [t["type"] for t in run["trace"]]
    assert types[0] == "run_created"
    assert "delegate" in types and "step_completed" in types
    assert "run_completed" in types
    transitions = [t["message"] for t in run["trace"] if t["type"] == "state_transition"]
    assert transitions[-1].endswith("completed")
    seqs = [t["seq"] for t in run["trace"]]
    assert seqs == list(range(1, len(seqs) + 1))


def test_end_to_end_run(orch):
    run = orch.create_run(
        "Research multi-agent orchestration, calculate 15% of 2400, and write a report")
    assert run["status"] == "completed"
    assert set(run["outputs"]) >= {"researcher", "analyst", "writer", "reviewer"}
    assert run["tokens_used"] > 0 and run["cost_usd"] > 0
    assert run["confidence"] >= 0.5
