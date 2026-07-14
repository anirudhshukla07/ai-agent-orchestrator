import os
# Use a shared cache in-memory SQLite database to keep it alive across multiple connections/sessions
os.environ["DATABASE_URL"] = "sqlite:///file:test_mem_db?mode=memory&cache=shared"

import shutil
import pytest
from fastapi.testclient import TestClient

from orchestrator.server import app, store
from orchestrator.store import DBWorkflowRun

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_db():
    # Clear database tables by deleting rows (preserves schema)
    from orchestrator.store import DBWorkflowRun, DBLedgerEvent
    with store.Session() as session:
        session.query(DBLedgerEvent).delete()
        session.query(DBWorkflowRun).delete()
        session.commit()
    yield


def test_session_memory_flow():
    # Session ID to group the runs
    session_id = "session_test_memory_123"

    # 1. Trigger the first question (establish context/history)
    response = client.post(
        "/api/workflows/run",
        json={
            "question": "What is the capital of Japan?",
            "session_id": session_id
        }
    )
    assert response.status_code == 200
    run1_id = response.json()["run_id"]

    # Verify first run completed and has a final response in DB
    response = client.get(f"/api/workflows/runs/{run1_id}")
    assert response.status_code == 200
    run1_details = response.json()
    assert run1_details["status"] == "COMPLETED"
    assert run1_details["final_response"] is not None

    # 2. Trigger the follow-up question in the same session
    # The follow-up query will ask about "its population".
    # In mock mode, if "its population" is queried and it retrieves the history of the session,
    # the mock logic returns a specific population string to prove it read the history.
    response = client.post(
        "/api/workflows/run",
        json={
            "question": "What is its population?",
            "session_id": session_id
        }
    )
    assert response.status_code == 200
    run2_id = response.json()["run_id"]

    # Verify second run completed
    response = client.get(f"/api/workflows/runs/{run2_id}")
    assert response.status_code == 200
    run2_details = response.json()
    assert run2_details["status"] == "COMPLETED"
    
    # Assert that the mock generator successfully leveraged session history to resolve the answer
    assert "The population of Tokyo is approximately 14 million." in run2_details["final_response"]
