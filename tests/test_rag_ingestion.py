import os
import shutil
import pytest
from fastapi.testclient import TestClient

# Set database URL to in-memory shared cache SQLite before importing server app
os.environ["DATABASE_URL"] = "sqlite:///file:test_ingest_db?mode=memory&cache=shared"

from orchestrator.server import app, store

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_workspace_and_db():
    # 1. Clear database tables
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


def test_ingestion_workflow_normal():
    # 1. Trigger normal ingestion via API
    response = client.post(
        "/api/workflows/ingest",
        json={"file_path": "Janes_China_Reference.pdf", "document_id": "doc_janes_01"}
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

    # 3. Query run details
    response = client.get(f"/api/workflows/runs/{run_id}")
    assert response.status_code == 200
    detail = response.json()
    
    # Assertions on state
    assert detail["state"]["needs_ocr"] is False
    assert len(detail["state"]["merged_chunks"]) == 1
    assert len(detail["state"]["vectors"]) == 1


def test_ingestion_workflow_scanned():
    # 1. Trigger scanned ingestion via API (ocr needed)
    response = client.post(
        "/api/workflows/ingest",
        json={"file_path": "Modern_Chinese_scanned_Navy.pdf", "document_id": "doc_scanned_02"}
    )
    assert response.status_code == 200
    run_id = response.json()["run_id"]

    # 2. Query run details
    response = client.get(f"/api/workflows/runs/{run_id}")
    assert response.status_code == 200
    detail = response.json()
    
    # Assertions on state showing OCR was invoked
    assert detail["state"]["needs_ocr"] is True
    assert len(detail["state"]["merged_chunks"]) == 2
    assert len(detail["state"]["vectors"]) == 2
