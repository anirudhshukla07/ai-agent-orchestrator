import os
# Use a shared cache in-memory SQLite database to keep it alive across multiple connections/sessions
os.environ["DATABASE_URL"] = "sqlite:///file:test_db?mode=memory&cache=shared"

import shutil
import pytest
from fastapi.testclient import TestClient
from orchestrator.server import app, store

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_workspace_and_db():
    # 1. Clear database tables by deleting rows (preserves schema)
    from orchestrator.store import DBWorkflowRun, DBLedgerEvent
    with store.Session() as session:
        session.query(DBLedgerEvent).delete()
        session.query(DBWorkflowRun).delete()
        session.commit()

    # 2. Clear artifacts
    test_workspace_dir = "./workspace_artefacts"
    if os.path.exists(test_workspace_dir):
        shutil.rmtree(test_workspace_dir)
        
    yield
    
    if os.path.exists(test_workspace_dir):
        shutil.rmtree(test_workspace_dir)


def test_serve_dashboard():
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert "Multiagent Orchestration Engine" in response.text


def test_list_runs_empty():
    response = client.get("/api/workflows/runs")
    assert response.status_code == 200
    assert response.json() == []


def test_run_workflow_trigger_and_query():
    # 1. Trigger the workflow via POST
    response = client.post(
        "/api/workflows/run",
        json={"question": "What catapults are used on the Fujian Type 003 aircraft carrier?"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "run_id" in data
    run_id = data["run_id"]

    # 2. Query historical runs
    response = client.get("/api/workflows/runs")
    assert response.status_code == 200
    runs = response.json()
    assert len(runs) == 1
    assert runs[0]["id"] == run_id
    assert runs[0]["status"] == "COMPLETED"

    # 3. Query specific run details
    response = client.get(f"/api/workflows/runs/{run_id}")
    assert response.status_code == 200
    run_detail = response.json()
    assert run_detail["status"] == "COMPLETED"
    assert "raw_answer" in run_detail["state"]
    assert "verdict" in run_detail["state"]
    
    assert len(run_detail["events"]) > 0


def test_stream_workflow_run():
    # 1. Trigger the workflow
    response = client.post(
        "/api/workflows/run",
        json={"question": "Since the HQ-10 uses active radar homing at 20 km, what is its intercept range?"}
    )
    run_id = response.json()["run_id"]

    # 2. Get the stream (since it's already completed in TestClient, it returns static history)
    response = client.get(f"/api/workflows/runs/{run_id}/stream")
    assert response.status_code == 200
    
    # Read the streamed lines
    stream_content = response.text
    assert "data: " in stream_content
    assert "[DONE]" in stream_content
    assert "is_trap" in stream_content
