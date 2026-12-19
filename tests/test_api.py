import os
import tempfile

os.environ["MEMORY_DB_PATH"] = os.path.join(tempfile.mkdtemp(), "api-mem.db")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_and_agents():
    h = client.get("/health").json()
    assert h["status"] == "ok" and "supervisor" in h["agents"]
    agents = client.get("/agents").json()
    names = [a["name"] for a in agents["agents"]]
    assert names == ["supervisor", "researcher", "analyst", "writer", "reviewer"]
    assert "calculator" in agents["tools"]


def test_run_lifecycle_via_api():
    r = client.post("/runs", json={
        "goal": "Research RAG hybrid search, calculate 15% of 2400, write a report"})
    assert r.status_code == 201
    run = r.json()
    assert run["status"] == "completed" and run["trace"]
    assert client.get(f"/runs/{run['id']}").json()["id"] == run["id"]
    assert any(x["id"] == run["id"] for x in client.get("/runs").json()["runs"])


def test_hitl_via_api():
    run = client.post("/runs", json={
        "goal": "Research agent memory and publish to production"}).json()
    assert run["status"] == "awaiting_approval"
    done = client.post(f"/runs/{run['id']}/approve", json={}).json()
    assert done["status"] == "completed"
    # second approve conflicts
    assert client.post(f"/runs/{run['id']}/approve", json={}).status_code == 409


def test_reject_and_memory_via_api():
    run = client.post("/runs", json={
        "goal": "Research RAG and write a report", "require_approval": True}).json()
    assert client.post(f"/runs/{run['id']}/reject",
                       json={"reason": "no"}).json()["status"] == "rejected"
    assert client.post("/memory", json={
        "content": "Supervisor delegation keeps agents focused"}).status_code == 201
    mem = client.get("/memory", params={"q": "supervisor delegation"}).json()
    assert mem["recall"] and mem["stats"]["semantic_count"] >= 1


def test_frontend_served_and_unknown_run_404():
    page = client.get("/")
    assert page.status_code == 200 and "Orchestration" in page.text
    assert client.get("/runs/nope").status_code == 404
