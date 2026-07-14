import os
# Use a shared cache in-memory SQLite database to keep it alive across multiple connections/sessions
os.environ["DATABASE_URL"] = "sqlite:///file:test_obs_db?mode=memory&cache=shared"

import json
import shutil
from datetime import datetime, timezone
import pytest
from fastapi.testclient import TestClient

from orchestrator.server import app, store
from orchestrator.store import DBWorkflowRun, DBLedgerEvent

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_db():
    # Clear database tables by deleting rows (preserves schema)
    with store.Session() as session:
        session.query(DBLedgerEvent).delete()
        session.query(DBWorkflowRun).delete()
        session.commit()
    yield


def test_observability_empty_database():
    metrics = store.get_observability_metrics()
    assert metrics["total_runs"] == 0
    assert metrics["success_count"] == 0
    assert metrics["failure_count"] == 0
    assert metrics["running_count"] == 0
    assert metrics["success_rate"] == 0.0
    assert metrics["failure_rate"] == 0.0
    assert metrics["total_cost"] == 0.0
    assert metrics["average_latency"] == 0.0
    assert metrics["workflows"] == {}
    assert metrics["errors"] == []


def test_observability_metrics_calculation():
    with store.Session() as session:
        # Run 1: Completed RAG Bot run
        run1 = DBWorkflowRun(
            id="run_1",
            name="rag_bot_workflow",
            state="{}",
            checkpoints="{}",
            session_id="session_1",
            user_input="Test Factual Query",
            workflow_selected="rag_bot_workflow",
            steps_executed='["analyzer", "retriever", "generator"]',
            tool_outputs="{}",
            retrieved_documents="[]",
            model_outputs="[]",
            final_response="Test answer",
            citations="[]",
            errors="[]",
            latency=10.5,
            cost=0.015
        )
        session.add(run1)

        event1 = DBLedgerEvent(
            run_id="run_1",
            index=0,
            timestamp=datetime.now(timezone.utc),
            node_id="generator",
            event_type="node_completed",
            payload="{}"
        )
        session.add(event1)

        # Run 2: Failed RAG Bot run
        run2 = DBWorkflowRun(
            id="run_2",
            name="rag_bot_workflow",
            state="{}",
            checkpoints="{}",
            session_id="session_1",
            user_input="Test Trap Query",
            workflow_selected="rag_bot_workflow",
            steps_executed='["analyzer"]',
            tool_outputs="{}",
            retrieved_documents="[]",
            model_outputs="[]",
            final_response=None,
            citations="[]",
            errors='["TimeoutError"]',
            latency=30.0,
            cost=0.030
        )
        session.add(run2)

        event2 = DBLedgerEvent(
            run_id="run_2",
            index=0,
            timestamp=datetime.now(timezone.utc),
            node_id="analyzer",
            event_type="error",
            payload='{"error": "TimeoutError"}'
        )
        session.add(event2)

        # Run 3: Completed Ingestion run
        run3 = DBWorkflowRun(
            id="run_3",
            name="rag_ingestion_workflow",
            state="{}",
            checkpoints="{}",
            session_id="session_2",
            user_input="Test Ingestion",
            workflow_selected="rag_ingestion_workflow",
            steps_executed='["parser", "embeddings"]',
            tool_outputs="{}",
            retrieved_documents="[]",
            model_outputs="[]",
            final_response="Success",
            citations="[]",
            errors="[]",
            latency=5.0,
            cost=0.005
        )
        session.add(run3)

        event3 = DBLedgerEvent(
            run_id="run_3",
            index=0,
            timestamp=datetime.now(timezone.utc),
            node_id="embeddings",
            event_type="node_completed",
            payload="{}"
        )
        session.add(event3)

        session.commit()

    # Query metrics and assert calculations
    metrics = store.get_observability_metrics()
    
    assert metrics["total_runs"] == 3
    assert metrics["success_count"] == 2
    assert metrics["failure_count"] == 1
    assert metrics["running_count"] == 0
    assert metrics["success_rate"] == 66.67
    assert metrics["failure_rate"] == 33.33
    assert metrics["total_cost"] == 0.05  # 0.015 + 0.030 + 0.005
    assert round(metrics["average_latency"], 2) == 15.17  # (10.5 + 30.0 + 5.0) / 3 = 15.16666...
    
    # Workflows validation
    assert "rag_bot_workflow" in metrics["workflows"]
    assert metrics["workflows"]["rag_bot_workflow"]["total_runs"] == 2
    assert metrics["workflows"]["rag_bot_workflow"]["success_rate"] == 50.0
    assert metrics["workflows"]["rag_bot_workflow"]["average_latency"] == 20.25
    assert metrics["workflows"]["rag_bot_workflow"]["total_cost"] == 0.045

    assert "rag_ingestion_workflow" in metrics["workflows"]
    assert metrics["workflows"]["rag_ingestion_workflow"]["total_runs"] == 1
    assert metrics["workflows"]["rag_ingestion_workflow"]["success_rate"] == 100.0
    assert metrics["workflows"]["rag_ingestion_workflow"]["average_latency"] == 5.0
    assert metrics["workflows"]["rag_ingestion_workflow"]["total_cost"] == 0.005

    # Errors validation
    assert len(metrics["errors"]) == 1
    assert metrics["errors"][0]["error"] == "TimeoutError"
    assert metrics["errors"][0]["count"] == 1


def test_observability_api_endpoint():
    # Trigger API query
    response = client.get("/api/observability/metrics")
    assert response.status_code == 200
    
    data = response.json()
    assert "total_runs" in data
    assert "success_rate" in data
    assert "total_cost" in data
    assert "average_latency" in data
    assert "workflows" in data
    assert "errors" in data
