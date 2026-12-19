"""Supervisor orchestration: an explicit graph state machine.

LangGraph mapping (honest note): this module implements the same shape a
LangGraph graph would have — nodes = supervisor/researcher/analyst/writer/
reviewer + HITL gate, edges = supervisor routing decisions, state = the run
dict, checkpoint = persisted run + episodic memory — but as a dependency-free
state machine so it runs and tests anywhere with no heavy installs. Porting
to LangGraph means wrapping each `_step_*` method as a node function and
`plan()` as the conditional edge; the state schema does not change. We do
NOT claim LangGraph is used at runtime in this build.
"""
from __future__ import annotations

import copy
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout

from .llm import estimate_tokens, get_llm
from .memory import MemoryStore
from .tools import calculator, extract_expression, kb_search, note_tool, web_search_stub

AGENTS = [
    {"name": "supervisor", "role": "Plans the task, delegates to specialists, owns budget + HITL gate",
     "tools": []},
    {"name": "researcher", "role": "Retrieves evidence from the knowledge base and memory",
     "tools": ["kb_search", "web_search"]},
    {"name": "analyst", "role": "Analyst/Coder: calculations, data reasoning, code-style breakdowns",
     "tools": ["calculator", "note"]},
    {"name": "writer", "role": "Drafts the final report from gathered evidence",
     "tools": ["note"]},
    {"name": "reviewer", "role": "Checks the draft for groundedness before completion",
     "tools": []},
]

RISKY = ("delete", "deploy", "publish", "send email", "send an email", "payment",
         "pay ", "production", "drop table", "transfer money", "post publicly")
# Illustrative mock price so cost budgets are demonstrable offline.
USD_PER_TOKEN = 0.000002
MAX_GOAL_LEN = 2000
MAX_RUNS_KEPT = 500
MAX_TRACE_EVENTS = 200
MAX_STEPS = 8
TERMINAL = {"completed", "failed", "rejected", "budget_exceeded"}
# Legal state-machine edges; anything else is a bug and raises.
ALLOWED_TRANSITIONS = {
    "queued": {"planning"},
    "planning": {"running"},
    "running": {"awaiting_approval", "completed", "failed", "budget_exceeded"},
    "awaiting_approval": {"running", "rejected"},
    "completed": set(), "failed": set(), "rejected": set(),
    "budget_exceeded": set(),
}


class Orchestrator:
    def __init__(self, memory: MemoryStore | None = None, llm=None):
        self.memory = memory or MemoryStore()
        self.llm = llm or get_llm()
        self.runs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._flaky_seen: set[str] = set()

    # ------------------------------------------------------------------ plan
    @staticmethod
    def plan(goal: str) -> list[str]:
        """Supervisor routing: which specialists, in what order."""
        g = goal.lower()
        pure_calc = bool(extract_expression(goal)) and not any(
            w in g for w in ("report", "research", "explain", "write", "compare", "summar"))
        if pure_calc and len(g.split()) <= 12:
            return ["analyst", "reviewer"]
        steps = ["researcher"]
        if extract_expression(goal) or any(w in g for w in
                ("analy", "calculat", "code", "data", "cost", "budget", "number", "%")):
            steps.append("analyst")
        steps += ["writer", "reviewer"]
        return steps

    # ------------------------------------------------------------------ runs
    def create_run(self, goal: str, max_tokens: int = 4000,
                   max_cost_usd: float = 0.05, require_approval: bool = False,
                   confidence_threshold: float = 0.5) -> dict:
        goal = str(goal).strip()
        if not 3 <= len(goal) <= MAX_GOAL_LEN:
            raise ValueError(f"goal must be 3-{MAX_GOAL_LEN} characters")
        if not 1 <= int(max_tokens) <= 20_000:
            raise ValueError("max_tokens must be 1-20000")
        if not 0 < float(max_cost_usd) <= 1.0:
            raise ValueError("max_cost_usd must be in (0, 1.0]")
        if not 0.0 <= float(confidence_threshold) <= 1.0:
            raise ValueError("confidence_threshold must be 0-1")
        run = {
            "id": uuid.uuid4().hex[:12], "goal": goal, "status": "queued",
            "plan": self.plan(goal), "step_index": 0, "outputs": {},
            "trace": [], "tokens_used": 0, "cost_usd": 0.0,
            "max_tokens": max_tokens, "max_cost_usd": max_cost_usd,
            "require_approval": require_approval,
            "confidence_threshold": confidence_threshold,
            "confidence": None, "pending_action": None, "result": None,
            "llm": self.llm.name, "created_at": time.time(), "gate_passed": False,
            "_lock": threading.Lock(), "_event_lock": threading.Lock(),
            "_deadline": time.monotonic() + max(
                5.0, min(float(os.getenv("RUN_TIMEOUT_SECONDS", "120")), 600.0)),
        }
        assert len(run["plan"]) <= MAX_STEPS
        with self._lock:
            # Bound in-process run storage: evict oldest terminal runs.
            while len(self.runs) >= MAX_RUNS_KEPT:
                terminal = [r for r in self.runs.values()
                            if r["status"] in TERMINAL]
                if not terminal:
                    raise ValueError("too many active runs; retry later")
                oldest = min(terminal, key=lambda r: r["created_at"])
                del self.runs[oldest["id"]]
                self._flaky_seen.discard(oldest["id"])
            self.runs[run["id"]] = run
        self._event(run, "supervisor", "run_created",
                    f"Goal received. Plan: {' → '.join(run['plan'])}")
        self._transition(run, "planning")
        self.memory.add_episodic(run["id"], "user", goal)
        self._execute(run)
        return self.public(run)

    def _execute(self, run: dict) -> None:
        self._transition(run, "running")
        while run["step_index"] < len(run["plan"]):
            agent = run["plan"][run["step_index"]]
            if time.monotonic() > run["_deadline"]:
                self._event(run, "supervisor", "run_timeout",
                            "Run deadline exceeded; stopping.")
                self._transition(run, "failed")
                return
            # --- HITL gate: before the writer commits; for writer-less plans
            # (pure calculation) gate before the analyst so require_approval /
            # risky goals can never bypass the human. ---
            gate_agent = "writer" if "writer" in run["plan"] else run["plan"][0]
            if agent == gate_agent and not run["gate_passed"]:
                reason = self._gate_reason(run)
                if reason:
                    run["pending_action"] = {"action": f"{gate_agent}_step", "reason": reason,
                                             "goal": run["goal"]}
                    self._event(run, "supervisor", "hitl_pause",
                                f"Human-in-the-loop gate: {reason}")
                    self._transition(run, "awaiting_approval")
                    return
                run["gate_passed"] = True
            # --- budget gate ---
            if run["tokens_used"] >= run["max_tokens"] or run["cost_usd"] >= run["max_cost_usd"]:
                self._event(run, "supervisor", "budget_stop",
                            f"Budget exhausted ({run['tokens_used']} tokens, "
                            f"${run['cost_usd']:.6f}) before {agent} step.")
                self._transition(run, "budget_exceeded")
                return
            ok = self._run_step_with_retries(run, agent)
            if not ok:
                self._transition(run, "failed")
                return
            if run["tokens_used"] > run["max_tokens"] or run["cost_usd"] > run["max_cost_usd"]:
                self._event(run, "supervisor", "budget_stop",
                            f"Budget exceeded after {agent} step "
                            f"({run['tokens_used']} tokens, ${run['cost_usd']:.6f}).")
                self._transition(run, "budget_exceeded")
                return
            run["step_index"] += 1
        run["result"] = run["outputs"].get("writer") or run["outputs"].get("analyst") \
            or run["outputs"].get("researcher") or ""
        # Persist a semantic memory so later runs can recall this outcome.
        self.memory.add_semantic(
            f"Run goal: {run['goal']} | Outcome: {str(run['result'])[:300]}",
            source=f"run:{run['id']}")
        self.memory.add_episodic(run["id"], "supervisor", "Run completed.")
        self._event(run, "supervisor", "run_completed",
                    f"Completed in {len(run['trace'])} trace events, "
                    f"{run['tokens_used']} tokens, ${run['cost_usd']:.6f} (mock estimate).")
        self._transition(run, "completed")

    def _gate_reason(self, run: dict) -> str | None:
        g = run["goal"].lower()
        risky = [w for w in RISKY if w in g]
        if risky:
            return f"risky action keyword(s) detected: {', '.join(risky)}"
        if run["require_approval"]:
            return "approval explicitly required for this run"
        conf = run["confidence"]
        if conf is not None and conf < run["confidence_threshold"]:
            return f"low research confidence ({conf:.2f} < {run['confidence_threshold']:.2f})"
        return None

    # ------------------------------------------------------------------ steps
    def _run_step_with_retries(self, run: dict, agent: str, max_retries: int = 2) -> bool:
        for attempt in range(1, max_retries + 2):
            try:
                self._event(run, "supervisor", "delegate",
                            f"Supervisor delegates to {agent} (attempt {attempt}).")
                output = self._step_with_timeout(run, agent)
                run["outputs"][agent] = output
                tokens = estimate_tokens(run["goal"] + output)
                run["tokens_used"] += tokens
                run["cost_usd"] = round(run["tokens_used"] * USD_PER_TOKEN, 8)
                self._event(run, agent, "step_completed",
                            output[:240], {"tokens": tokens})
                self.memory.add_episodic(run["id"], agent, output[:500])
                return True
            except Exception as exc:  # noqa: BLE001
                # Never leak raw exception text (paths/provider errors) to API.
                retryable = not isinstance(exc, (TimeoutError, ValueError, KeyError))
                will_retry = retryable and attempt <= max_retries
                self._event(run, agent, "step_retry" if will_retry else "step_failed",
                            f"{agent} attempt {attempt} failed "
                            f"({type(exc).__name__})"
                            + ("; retrying." if will_retry else "."))
                if not will_retry:
                    return False
        return False

    def _step_with_timeout(self, run: dict, agent: str) -> str:
        timeout = max(1.0, min(float(os.getenv("STEP_TIMEOUT_SECONDS", "30")), 120.0))
        remaining = run["_deadline"] - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("run deadline exceeded")
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            return pool.submit(self._step, run, agent).result(
                timeout=min(timeout, remaining))
        except FuturesTimeout:
            raise TimeoutError(f"{agent} step timed out") from None
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _step(self, run: dict, agent: str) -> str:
        goal = run["goal"]
        # Deterministic flake for retry testing/demos.
        if "flaky" in goal.lower() and run["id"] not in self._flaky_seen and agent == "researcher":
            self._flaky_seen.add(run["id"])
            raise RuntimeError("simulated transient tool failure (flaky demo)")

        if agent == "researcher":
            kb = kb_search(goal)
            self._event(run, agent, "tool_call", "kb_search over seeded documents",
                        {"hits": [h["id"] for h in kb["hits"]]})
            recalled = self.memory.recall(goal, top_k=2)
            if recalled:
                self._event(run, agent, "memory_recall",
                            f"Recalled {len(recalled)} semantic memories.",
                            {"scores": [r["score"] for r in recalled]})
            if not kb["hits"]:
                stub = web_search_stub(goal)
                self._event(run, agent, "tool_call",
                            "web_search stub invoked (no live provider configured)",
                            {"stub": True})
                run["confidence"] = 0.35
                return self.llm.generate(agent, goal,
                                         "No KB evidence; web search is a stub, so evidence is weak.")
            run["confidence"] = round(min(0.95, 0.55 + 0.15 * len(kb["hits"])), 2)
            evidence = " ".join(f"[{h['title']}] {h['snippet']}" for h in kb["hits"])
            if recalled:
                evidence += " Prior memory: " + recalled[0]["content"][:160]
            return self.llm.generate(agent, goal, evidence)

        if agent == "analyst":
            expr = extract_expression(goal)
            parts = []
            if expr:
                calc = calculator(expr)
                self._event(run, agent, "tool_call", f"calculator({expr})", calc)
                if calc["ok"]:
                    parts.append(f"Calculation: {calc['expression']} = {calc['result']}.")
                else:
                    parts.append(f"Calculator could not evaluate '{expr}': {calc.get('error')}")
            if any(w in goal.lower() for w in ("code", "function", "script")):
                parts.append("Code breakdown: define inputs, validate, core logic, "
                             "error handling, tests — implemented as a reviewed plan, "
                             "not silently executed.")
            research = run["outputs"].get("researcher", "")
            if research:
                parts.append("Based on research: " + research[:300])
            return self.llm.generate(agent, goal, " ".join(parts))

        if agent == "writer":
            context = " ".join(run["outputs"].get(a, "") for a in ("researcher", "analyst"))
            draft = self.llm.generate(agent, goal, context[:900])
            note = note_tool(self.memory, run["id"], f"Draft note for '{goal}': {draft[:200]}")
            self._event(run, agent, "tool_call", "note saved to semantic memory", note)
            return draft

        if agent == "reviewer":
            draft = run["outputs"].get("writer") or run["outputs"].get("analyst", "")
            grounded = bool(run["outputs"].get("researcher")) or "Calculation" in draft
            verdict = ("grounded in retrieved evidence" if grounded
                       else "limited evidence — flagged for the human")
            return self.llm.generate(agent, goal,
                                     f"Draft length {len(draft.split())} words; {verdict}.")
        raise ValueError(f"unknown agent {agent}")

    # ------------------------------------------------------------------ HITL
    def approve(self, run_id: str, edited_goal: str | None = None,
                edited_instruction: str | None = None) -> dict:
        run = self._get(run_id)
        # Hold the per-run lock for check+resume: a concurrent second approve
        # can never also pass the status check (double-approve race).
        with run["_lock"]:
            return self._approve_locked(run, run_id, edited_goal, edited_instruction)

    def _approve_locked(self, run, run_id, edited_goal, edited_instruction) -> dict:
        if run["status"] != "awaiting_approval":
            raise ValueError(f"run is {run['status']}, not awaiting_approval")
        for label, value in (("edited_goal", edited_goal),
                             ("edited_instruction", edited_instruction)):
            if value is not None and not 1 <= len(str(value).strip()) <= MAX_GOAL_LEN:
                raise ValueError(f"{label} must be 1-{MAX_GOAL_LEN} characters")
        if edited_goal:
            run["goal"] = edited_goal
            self._event(run, "human", "hitl_edit", f"Human edited goal to: {edited_goal}")
        if edited_instruction:
            run["goal"] = f"{run['goal']} ({edited_instruction})"
            self._event(run, "human", "hitl_edit",
                        f"Human added instruction: {edited_instruction}")
        run["gate_passed"] = True
        run["pending_action"] = None
        self._event(run, "human", "hitl_approve", "Human approved; resuming run.")
        self.memory.add_episodic(run_id, "human", "Approved HITL gate.")
        self.memory.add_audit(run_id, "human", "approve",
                              "edited" if (edited_goal or edited_instruction) else "")
        self._execute(run)
        return self.public(run)

    def reject(self, run_id: str, reason: str = "") -> dict:
        run = self._get(run_id)
        with run["_lock"]:
            return self._reject_locked(run, run_id, str(reason)[:500])

    def _reject_locked(self, run, run_id, reason: str) -> dict:
        if run["status"] != "awaiting_approval":
            raise ValueError(f"run is {run['status']}, not awaiting_approval")
        run["pending_action"] = None
        self._event(run, "human", "hitl_reject",
                    f"Human rejected the gated action. {reason}".strip())
        self.memory.add_episodic(run_id, "human", f"Rejected HITL gate. {reason}")
        self.memory.add_audit(run_id, "human", "reject", reason)
        self._transition(run, "rejected")
        return self.public(run)

    # ------------------------------------------------------------------ misc
    def _get(self, run_id: str) -> dict:
        if run_id not in self.runs:
            raise KeyError(run_id)
        return self.runs[run_id]

    def get_run(self, run_id: str) -> dict:
        return self.public(self._get(run_id))

    def list_runs(self, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        return [self.public(r) for r in sorted(
            self.runs.values(), key=lambda r: -r["created_at"])[:limit]]

    def _transition(self, run: dict, status: str) -> None:
        old = run["status"]
        if status not in ALLOWED_TRANSITIONS.get(old, set()):
            raise ValueError(f"illegal transition {old} -> {status}")
        run["status"] = status
        self._event(run, "supervisor", "state_transition", f"{old} → {status}")

    def _event(self, run: dict, agent: str, type_: str, message: str, data=None) -> None:
        with run["_event_lock"]:  # seq stays gapless under concurrent steps
            if len(run["trace"]) >= MAX_TRACE_EVENTS:
                return
            run["trace"].append({"seq": len(run["trace"]) + 1, "ts": time.time(),
                                 "agent": agent, "type": type_,
                                 "message": str(message)[:1000],
                                 "data": data or {}})

    @staticmethod
    def public(run: dict) -> dict:
        # Deep copy: callers/serialisers never see live mutation or internals.
        return copy.deepcopy({k: run[k] for k in
                ("id", "goal", "status", "plan", "step_index", "outputs", "trace",
                 "tokens_used", "cost_usd", "max_tokens", "max_cost_usd",
                 "confidence", "pending_action", "result", "llm", "created_at")})
