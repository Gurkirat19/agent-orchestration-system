"""Tools available to specialist agents.

Every tool returns a plain dict so traces stay JSON-serialisable.
The web-search tool is an honest stub: it never fabricates results.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from collections import Counter

SEEDED_DOCS = [
    {"id": "doc-rag", "title": "RAG Pipeline Notes",
     "text": "Retrieval augmented generation combines dense vector search with BM25 keyword search and reranking. Hybrid retrieval improves recall for exact terms like error codes while dense vectors capture semantic similarity. Grounded answers should cite retrieved chunks and verify citations."},
    {"id": "doc-agents", "title": "Multi-Agent Orchestration Notes",
     "text": "A supervisor agent delegates subtasks to specialist agents such as a researcher, analyst, writer and reviewer. Supervisor delegation keeps each agent focused, makes traces auditable, and allows human-in-the-loop escalation when confidence is low or an action is risky."},
    {"id": "doc-memory", "title": "Agent Memory Design",
     "text": "Episodic memory stores what happened in past runs. Semantic memory stores facts and notes that can be recalled by similarity search such as TF-IDF or vector embeddings in ChromaDB. Persistent memory in SQLite or PostgreSQL survives restarts."},
    {"id": "doc-fastapi", "title": "FastAPI Backend Notes",
     "text": "FastAPI provides async Python APIs with Pydantic validation and automatic OpenAPI docs. Background work can run on an in-process asyncio queue for demos or Redis with Celery workers in production. Docker packages the service reproducibly."},
    {"id": "doc-eval", "title": "LLM Evaluation Notes",
     "text": "Evaluate LLM systems with groundedness checks, citation verification, latency, token cost budgets and task success rate. A reviewer agent can score drafts against retrieved evidence before a human approves publication."},
    {"id": "doc-cost", "title": "LLM Cost Control",
     "text": "Per-run token and cost budgets stop runaway agent loops. Rate limiting, provider fallback routing and caching reduce cost. Track tokens per agent step so expensive steps are visible in the run trace."},
]

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max}
MAX_EXPR_LEN = 200
MAX_NODES = 100
MAX_ABS_VALUE = 1e15
MAX_EXPONENT = 64


def _check(value):
    """Reject bools, non-finite and absurd magnitudes at every step (DoS guard)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("non-numeric value")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite result")
    if abs(value) > MAX_ABS_VALUE:
        raise ValueError("result magnitude too large")
    return value


def _eval(node, depth=0):
    if depth > 32:
        raise ValueError("expression too deeply nested")
    if isinstance(node, ast.Expression):
        return _eval(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        return _check(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left, depth + 1), _eval(node.right, depth + 1)
        if isinstance(node.op, ast.Pow):
            # 9**9**9-style exponent DoS: bound exponent AND estimated result size
            # before computing anything.
            if abs(right) > MAX_EXPONENT:
                raise ValueError("exponent too large")
            if left == 0 and right < 0:
                raise ValueError("zero to a negative power")
            if abs(left) > 1 and right > 0 and right * math.log10(abs(left)) > 15:
                raise ValueError("result magnitude too large")
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ValueError("division by zero")
        return _check(_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _check(_OPS[type(node.op)](_eval(node.operand, depth + 1)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        name, args = node.func.id, [_eval(a, depth + 1) for a in node.args]
        if name in ("sqrt", "abs") and len(args) != 1:
            raise ValueError(f"{name} takes 1 argument")
        if name == "sqrt" and args[0] < 0:
            raise ValueError("sqrt of negative number")
        if name == "round":
            if not 1 <= len(args) <= 2:
                raise ValueError("round takes 1-2 arguments")
            if len(args) == 2 and (int(args[1]) != args[1] or not -10 <= args[1] <= 10):
                raise ValueError("round digits out of range")
            args = [args[0]] + ([int(args[1])] if len(args) == 2 else [])
        if name in ("min", "max") and not 1 <= len(args) <= 20:
            raise ValueError(f"{name} takes 1-20 arguments")
        return _check(_FUNCS[name](*args))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> dict:
    """Safely evaluate an arithmetic expression (AST whitelist, no eval())."""
    if not isinstance(expression, str) or len(expression) > MAX_EXPR_LEN:
        return {"tool": "calculator", "ok": False, "error": "expression too long"}
    # "%" before a number is modulo (5 % 0); otherwise percent (15% of 2400).
    expr = re.sub(r"%(?=\s*\d)", " \x00 ", expression.strip())
    expr = expr.replace("%", "/100").replace("\x00", "%")
    expr = expr.replace("^", "**").strip(" ,")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)  # thousands separators only
    expr = re.sub(r"\bof\b", "*", expr)
    # Reject (don't silently strip) anything outside the arithmetic alphabet:
    # quotes, attribute access, dunders, names other than whitelisted funcs.
    names = set(re.findall(r"[a-zA-Z_]+", expr))
    if not names <= set(_FUNCS) or re.search(r"[^0-9a-zA-Z_+\-*/().,% ]", expr):
        return {"tool": "calculator", "ok": False, "error": "unsupported expression"}
    if not re.search(r"\d", expr):
        return {"tool": "calculator", "ok": False, "error": "no numeric expression found"}
    try:
        tree = ast.parse(expr, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
            raise ValueError("expression too complex")
        value = _eval(tree)
    except Exception as exc:  # noqa: BLE001 - surfaced to trace
        return {"tool": "calculator", "ok": False, "expression": expr, "error": str(exc)}
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {"tool": "calculator", "ok": True, "expression": expr, "result": value}


def extract_expression(text: str) -> str | None:
    m = re.search(r"(\d[\d,]*(?:\.\d+)?\s*%\s*of\s*\d[\d,]*(?:\.\d+)?)", text, re.I)
    if m:
        return m.group(1)
    m = re.search(r"((?:sqrt|abs|round|min|max)?\s*\(?\s*\d[\d,]*(?:\.\d+)?(?:\s*[-+*/^%]\s*\(?\s*\d[\d,]*(?:\.\d+)?\)?)+)", text)
    return m.group(1) if m else None


_STOP = set("the a an and or of to in for on with is are research write report "
            "explain summarise summarize describe tell about please give".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def kb_search(query: str, docs=None, top_k: int = 3) -> dict:
    """Keyword/TF-IDF-style search over the seeded knowledge base."""
    docs = docs if docs is not None else SEEDED_DOCS
    query = str(query)[:500]
    top_k = max(1, min(int(top_k), 10))
    q = Counter(_tokens(query))
    scored = []
    for doc in docs:
        words = Counter(_tokens(doc["title"] + " " + doc["text"]))
        score = sum(min(words[w], 3) for w in q if len(w) > 2)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda s: -s[0])
    hits = [{"id": d["id"], "title": d["title"], "snippet": d["text"][:220], "score": s}
            for s, d in scored[:top_k]]
    return {"tool": "kb_search", "ok": True, "query": query, "hits": hits}


def web_search_stub(query: str) -> dict:
    """Honest stub — no live web access is configured, nothing is invented."""
    return {"tool": "web_search", "ok": False, "stub": True, "query": query,
            "hits": [], "note": "Web search is a labelled stub in this build; "
                                "wire a real provider (e.g. Tavily/Bing) via env to enable it."}


def note_tool(store, run_id: str, text: str) -> dict:
    # Notes are data in memory, never a file path — no path traversal surface.
    text = str(text)[:1000]
    note_id = store.add_semantic(text, source=f"note:{run_id}"[:80])
    return {"tool": "note", "ok": True, "note_id": note_id, "text": text}


TOOL_REGISTRY = {
    "calculator": {"description": "Safe arithmetic via AST-whitelisted evaluator", "agents": ["analyst"]},
    "kb_search": {"description": "Search seeded knowledge-base documents", "agents": ["researcher"]},
    "web_search": {"description": "Web search (honest stub, no fabricated results)", "agents": ["researcher"]},
    "note": {"description": "Persist a note into semantic memory", "agents": ["writer", "analyst"]},
}
