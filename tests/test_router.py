import os
# Use a shared cache in-memory SQLite database to keep it alive across multiple connections/sessions
os.environ["DATABASE_URL"] = "sqlite:///file:test_router_db?mode=memory&cache=shared"

import shutil
import pytest
from fastapi.testclient import TestClient

from orchestrator.server import app, store
from orchestrator.workflows.router import WorkflowRouter

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_workspace_and_db():
    # Clear database tables by deleting rows (preserves schema)
    from orchestrator.store import DBWorkflowRun, DBLedgerEvent
    with store.Session() as session:
        session.query(DBLedgerEvent).delete()
        session.query(DBWorkflowRun).delete()
        session.commit()

    # Clear artifacts
    test_workspace_dir = "./workspace_artefacts"
    if os.path.exists(test_workspace_dir):
        shutil.rmtree(test_workspace_dir)
        
    yield
    
    if os.path.exists(test_workspace_dir):
        shutil.rmtree(test_workspace_dir)


@pytest.mark.asyncio
async def test_workflow_router_direct_routing():
    # 1. Test standard question (should route to rag_bot_workflow)
    decision = await WorkflowRouter.route({"question": "What is the guidance system of HQ-10?"})
    assert decision.workflow_selected == "rag_bot_workflow"
    assert decision.confidence == 1.0

    # 2. Test ingestion question (should route to rag_ingestion_workflow)
    decision = await WorkflowRouter.route({"question": "Please ingest /data/report.pdf with id doc_1"})
    assert decision.workflow_selected == "rag_ingestion_workflow"
    assert decision.confidence == 1.0

    # 3. Test schema-based ingestion routing
    decision = await WorkflowRouter.route({"file_path": "/data/report.pdf", "document_id": "doc_1"})
    assert decision.workflow_selected == "rag_ingestion_workflow"
    assert decision.confidence == 1.0


def test_api_workflows_route_endpoint():
    # Test standard route selection
    response = client.post(
        "/api/workflows/route",
        json={
            "inputs": {"question": "What is the intercept range of HQ-10?"},
            "session_id": "session_route_1"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "run_id" in data
    assert data["workflow_selected"] == "rag_bot_workflow"
    assert data["confidence"] == 1.0
    assert "reason" in data

    # Test ingestion route selection
    response = client.post(
        "/api/workflows/route",
        json={
            "inputs": {
                "file_path": "/path/to/spec.pdf",
                "document_id": "spec_doc_01"
            },
            "session_id": "session_route_2"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "run_id" in data
    assert data["workflow_selected"] == "rag_ingestion_workflow"


def test_api_legacy_run_dynamic_routing():
    # Calling the legacy run endpoint with a standard question should route to rag_bot_workflow
    response = client.post(
        "/api/workflows/run",
        json={
            "question": "What catapults are used on the Fujian Type 003?",
            "session_id": "session_route_3"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "run_id" in data
    assert data["workflow_selected"] == "rag_bot_workflow"

    # Verify database entry has the correct selected workflow
    run_id = data["run_id"]
    response = client.get(f"/api/workflows/runs/{run_id}")
    assert response.status_code == 200
    run_details = response.json()
    assert run_details["workflow_selected"] == "rag_bot_workflow"
    assert run_details["session_id"] == "session_route_3"
