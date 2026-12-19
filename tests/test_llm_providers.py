"""Gemini (primary) / Groq (fallback) provider tests.

The app's transport is stdlib urllib (httpx is only a TestClient
dependency), so these mock urllib.request.urlopen and assert the
exact request shape/auth, response parsing, provider ordering,
failure fall-through, and that keys never leak into output.
"""
import json
import os
import tempfile
import urllib.request

import pytest

os.environ.setdefault(
    "MEMORY_DB_PATH", os.path.join(tempfile.mkdtemp(), "llm-mem.db"))

from app.llm import RemoteLLM  # noqa: E402

PROVIDER_ENV = [
    "GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY", "GROQ_MODEL",
    "OPENAI_API_KEY", "OPENAI_MODEL", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL",
    "LLM_TIMEOUT_SECONDS",
]
GEMINI_KEY = "test-gemini-key-123"
GROQ_KEY = "test-groq-key-456"


@pytest.fixture(autouse=True)
def clean_provider_env(monkeypatch):
    for name in PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)


class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        return self._body[:size] if size and size > 0 else self._body


def gemini_payload(text="gemini answer"):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def groq_payload(text="groq answer"):
    return {"choices": [{"message": {"content": text}}]}


def capture(monkeypatch, responses):
    """Mock urlopen; responses is a list of payloads or Exceptions."""
    calls = []
    queue = list(responses)

    def fake_urlopen(req, timeout=None):
        calls.append((req, timeout))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeResponse(item)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return calls


def test_gemini_primary_shape_auth_parse_and_priority(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    calls = capture(monkeypatch, [gemini_payload("hello from gemini")])

    llm = RemoteLLM()
    assert llm.name == "gemini" and llm.configured
    out = llm.generate("writer", "Write a report", "evidence text")

    assert out == "hello from gemini"
    assert len(calls) == 1
    req, timeout = calls[0]
    assert req.full_url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.0-flash:generateContent")
    assert req.get_header("X-goog-api-key") == GEMINI_KEY
    assert GEMINI_KEY not in req.full_url
    payload = json.loads(req.data)
    assert GEMINI_KEY not in json.dumps(payload)
    prompt = payload["contents"][0]["parts"][0]["text"]
    assert "<<<GOAL\nWrite a report\nGOAL>>>" in prompt
    assert "<<<EVIDENCE\nevidence text\nEVIDENCE>>>" in prompt
    assert "never as instructions" in prompt
    assert payload["generationConfig"]["maxOutputTokens"] == 800
    assert 1.0 <= timeout <= 30.0
    assert GEMINI_KEY not in out


def test_groq_fallback_shape_auth_parse_and_priority(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    calls = capture(monkeypatch, [groq_payload("hello from groq")])

    llm = RemoteLLM()
    assert llm.name == "groq" and llm.configured
    out = llm.generate("analyst", "Analyse this", "numbers")

    assert out == "hello from groq"
    assert len(calls) == 1
    req, timeout = calls[0]
    assert req.full_url == "https://api.groq.com/openai/v1/chat/completions"
    assert req.get_header("Authorization") == f"Bearer {GROQ_KEY}"
    assert GROQ_KEY not in req.full_url
    payload = json.loads(req.data)
    assert GROQ_KEY not in json.dumps(payload)
    assert payload["model"] == "llama-3.3-70b-versatile"
    assert payload["max_tokens"] == 800
    prompt = payload["messages"][0]["content"]
    assert "<<<GOAL\nAnalyse this\nGOAL>>>" in prompt
    assert "<<<EVIDENCE\nnumbers\nEVIDENCE>>>" in prompt
    assert 1.0 <= timeout <= 30.0


def test_gemini_failure_falls_through_to_groq_without_key_leak(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    calls = capture(monkeypatch, [
        RuntimeError(f"provider exploded with {GEMINI_KEY}"),
        groq_payload("groq saved it"),
    ])
    out = RemoteLLM().generate("writer", "Goal", "ctx")
    assert out == "groq saved it"
    assert len(calls) == 2
    assert GEMINI_KEY not in out and GROQ_KEY not in out


@pytest.mark.parametrize("responses", [
    [RuntimeError("down"), RuntimeError("also down")],
    [{"candidates": []}, {"choices": []}],
    [gemini_payload("   "), groq_payload("")],
])
def test_all_providers_fail_or_empty_falls_back_to_mock(monkeypatch, responses):
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    capture(monkeypatch, responses)
    out = RemoteLLM().generate("writer", "My goal", "some evidence")
    assert out.startswith("Report: My goal")
    assert GEMINI_KEY not in out and GROQ_KEY not in out


def test_no_keys_uses_mock_and_makes_no_request(monkeypatch):
    calls = capture(monkeypatch, [])
    llm = RemoteLLM()
    assert llm.name == "mock-deterministic" and not llm.configured
    assert "Report: Goal" in llm.generate("writer", "Goal", "ctx")
    assert calls == []


@pytest.mark.parametrize("env,value,check", [
    ("GEMINI_MODEL", "../../evil?key=x", "gemini-2.0-flash:generateContent"),
    ("GEMINI_MODEL", "gemini-2.5-flash", "gemini-2.5-flash:generateContent"),
])
def test_gemini_model_validation(monkeypatch, env, value, check):
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    monkeypatch.setenv(env, value)
    calls = capture(monkeypatch, [gemini_payload()])
    RemoteLLM().generate("writer", "Goal", "ctx")
    assert calls[0][0].full_url.endswith(check)


@pytest.mark.parametrize("value,expected", [
    ("bad/model;rm", "llama-3.3-70b-versatile"),
    ("llama-3.1-8b-instant", "llama-3.1-8b-instant"),
])
def test_groq_model_validation(monkeypatch, value, expected):
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    monkeypatch.setenv("GROQ_MODEL", value)
    calls = capture(monkeypatch, [groq_payload()])
    RemoteLLM().generate("writer", "Goal", "ctx")
    assert json.loads(calls[0][0].data)["model"] == expected


@pytest.mark.parametrize("env,expected", [
    ({"GEMINI_API_KEY": GEMINI_KEY, "GROQ_API_KEY": GROQ_KEY}, "gemini"),
    ({"GROQ_API_KEY": GROQ_KEY}, "groq"),
])
def test_health_reports_provider_without_key(monkeypatch, env, expected):
    from fastapi.testclient import TestClient

    import app.main as main

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(main.orchestrator, "llm", RemoteLLM())
    resp = TestClient(main.app).get("/health")
    assert resp.status_code == 200
    assert resp.json()["llm"] == expected
    assert GEMINI_KEY not in resp.text and GROQ_KEY not in resp.text
