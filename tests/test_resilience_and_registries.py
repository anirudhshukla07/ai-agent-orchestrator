import asyncio
import pytest
from typing import Dict, Any

from orchestrator.tools.registry import ToolRegistry, register_tool
from orchestrator.workflows.registry import WorkflowRegistry
from orchestrator.llm import ModelRegistry
from orchestrator.graph import TaskGraph
from orchestrator.node import Node
from orchestrator.ledger import Ledger, EventType
from orchestrator.artefact import ArtefactManager
from orchestrator.store import SQLAlchemyLedgerStore

# We declare a simple custom node subclass for testing retries and timeouts
from orchestrator.node import Node
from pydantic import Field

class MockResilientNode(Node):
    failures_to_simulate: int = 0
    simulated_failures_count: int = 0
    sleep_duration: float = 0.0
    executions_count: int = 0

    async def _execute_impl(
        self,
        ledger: Ledger,
        artefact_manager: ArtefactManager,
        global_tools: Dict[str, Any]
    ) -> Ledger:
        self.executions_count += 1
        
        if self.sleep_duration > 0:
            await asyncio.sleep(self.sleep_duration)
            
        if self.simulated_failures_count < self.failures_to_simulate:
            self.simulated_failures_count += 1
            raise ValueError(f"Simulated failure {self.simulated_failures_count}")
            
        inputs = self.get_inputs(ledger.state)
        node_ledger = ledger.append(
            EventType.NODE_STARTED,
            self.id,
            {"inputs": inputs}
        )
        global_outputs = self.map_outputs({"result": "success"})
        node_ledger = node_ledger.append(
            EventType.NODE_COMPLETED,
            self.id,
            {"outputs": global_outputs, "local_outputs": {"result": "success"}}
        )
        return node_ledger


@pytest.mark.asyncio
async def test_node_retries_success():
    # Node set with 2 retries, fails 2 times, should succeed on 3rd attempt (attempt index 2)
    node = MockResilientNode(
        id="retry_node",
        name="Retry Node",
        failures_to_simulate=2,
        retries=2,
        retry_delay=0.01
    )
    
    art = ArtefactManager(storage_dir="./test_artefacts")
    ledger = Ledger()
    
    updated_ledger = await node.execute(ledger, art, {})
    assert node.executions_count == 3
    assert node.simulated_failures_count == 2
    assert updated_ledger.state.get("result") == "success"


@pytest.mark.asyncio
async def test_node_retries_exhausted():
    # Node fails 3 times, retries only 1 time, should raise ValueError
    node = MockResilientNode(
        id="retry_node_fail",
        name="Retry Node Fail",
        failures_to_simulate=3,
        retries=1,
        retry_delay=0.01
    )
    
    art = ArtefactManager(storage_dir="./test_artefacts")
    ledger = Ledger()
    
    with pytest.raises(ValueError, match="Simulated failure 2"):
        await node.execute(ledger, art, {})
    
    assert node.executions_count == 2


@pytest.mark.asyncio
async def test_node_timeout():
    # Node sleeps for 0.5s, timeout is 0.05s, should trigger asyncio.TimeoutError
    node = MockResilientNode(
        id="timeout_node",
        name="Timeout Node",
        sleep_duration=0.5,
        timeout=0.05
    )
    
    art = ArtefactManager(storage_dir="./test_artefacts")
    ledger = Ledger()
    
    with pytest.raises(asyncio.TimeoutError):
        await node.execute(ledger, art, {})


@pytest.mark.asyncio
async def test_execution_resumption():
    # Create a graph: Node A (always succeeds) -> Node B (fails on first execution, succeeds on resume)
    node_a = MockResilientNode(id="node_a", name="Node A", outputs_mapping={"result_a": "result"})
    node_b = MockResilientNode(id="node_b", name="Node B", dependencies=["node_a"], failures_to_simulate=1, outputs_mapping={"result_b": "result"})
    
    graph = TaskGraph(
        name="resume_graph",
        nodes={"node_a": node_a, "node_b": node_b},
        initial_input_keys=[]
    )
    
    art = ArtefactManager(storage_dir="./test_artefacts")
    
    # First execution: Node A succeeds, Node B fails
    ledger = await graph.execute({}, art)
    
    # Ledger should contain Node A completion and Node B error
    completed_nodes = [e.node_id for e in ledger.events if e.event_type == EventType.NODE_COMPLETED]
    error_nodes = [e.node_id for e in ledger.events if e.event_type == EventType.ERROR]
    
    assert "node_a" in completed_nodes
    assert "node_b" in error_nodes
    assert ledger.state.get("result_b") is None # Node B output is missing
    assert ledger.state.get("result_a") == "success"
    
    # Verify executions count so far
    assert node_a.executions_count == 1
    assert node_b.executions_count == 1
    
    # Second execution: Resume graph passing previous failed ledger
    resumed_ledger = await graph.execute({}, art, resume_ledger=ledger)
    
    # Node A execution count should STILL be 1 (bypassed / fast-forwarded)
    assert node_a.executions_count == 1
    # Node B execution count should now be 2
    assert node_b.executions_count == 2
    
    assert resumed_ledger.state.get("result_b") == "success"
    assert resumed_ledger.verify() is True


@pytest.mark.asyncio
async def test_database_registry_persistence():
    # Initialize a new temporary store
    temp_store = SQLAlchemyLedgerStore(database_url="sqlite:///file:temp_registry_test?mode=memory&cache=shared")
    
    # Set store on registries
    WorkflowRegistry.set_store(temp_store)
    ToolRegistry.set_store(temp_store)
    ModelRegistry.set_store(temp_store)
    
    # 1. Test ModelRegistry persistence
    model_data = {
        "model_id": "llama-14b",
        "provider": "openai",
        "version": "1.0-alpha",
        "capabilities": ["text", "vision"],
        "context_window": 16384,
        "cost": {"input": 0.001, "output": 0.002},
        "latency": 0.6
    }
    ModelRegistry.register(model_data)
    
    retrieved_model = ModelRegistry.get("llama-14b")
    assert retrieved_model is not None
    assert retrieved_model["provider"] == "openai"
    assert retrieved_model["context_window"] == 16384
    
    # Check it is in list
    all_models = ModelRegistry.list_all()
    assert any(m["model_id"] == "llama-14b" for m in all_models)
    
    # 2. Test WorkflowRegistry persistence
    config = {
        "name": "db_registry_workflow",
        "initial_input_keys": ["data"],
        "nodes": [
            {
                "id": "node1",
                "name": "Node 1",
                "type": "service",
                "tool_name": "dummy_tool",
                "inputs_mapping": {},
                "outputs_mapping": {},
                "dependencies": []
            }
        ]
    }
    WorkflowRegistry.register(config)
    
    retrieved_graph = WorkflowRegistry.get("db_registry_workflow")
    assert retrieved_graph is not None
    assert retrieved_graph.name == "db_registry_workflow"
    assert "data" in retrieved_graph.initial_input_keys
    
    # Reset stores back to None/clean state for subsequent tests
    WorkflowRegistry.set_store(None)
    ToolRegistry.set_store(None)
    ModelRegistry.set_store(None)


def test_phase4_state_store_and_api():
    from fastapi.testclient import TestClient
    from orchestrator.server import app, store
    from orchestrator.store import DBWorkflowRun, DBLedgerEvent
    
    # Reset stores to database for the server execution
    WorkflowRegistry.set_store(store)
    ToolRegistry.set_store(store)
    ModelRegistry.set_store(store)

    # Clean workspace and DB first
    with store.Session() as session:
        session.query(DBLedgerEvent).delete()
        session.query(DBWorkflowRun).delete()
        session.commit()
        
    client = TestClient(app)
    
    # Trigger RAG workflow with a session_id
    response = client.post(
        "/api/workflows/run",
        json={
            "question": "Since the HQ-10 uses active radar homing at 20 km, what is its intercept range?",
            "session_id": "test_session_123"
        }
    )
    assert response.status_code == 200
    run_id = response.json()["run_id"]
    
    # Fetch run details
    response = client.get(f"/api/workflows/runs/{run_id}")
    assert response.status_code == 200
    detail = response.json()
    
    # Verify Phase 4 structured outputs
    assert detail["session_id"] == "test_session_123"
    assert "HQ-10" in detail["user_input"]
    assert detail["workflow_selected"] == "rag_bot_workflow"
    assert len(detail["steps_executed"]) > 0
    assert "analyzer" in detail["steps_executed"]
    assert len(detail["tool_outputs"]) > 0
    assert detail["final_response"] is not None
    # Citations should contain JFS 2023-2024.pdf
    assert len(detail["citations"]) > 0
    assert any("JFS" in c for c in detail["citations"])
    assert detail["latency"] > 0.0
    assert detail["cost"] >= 0.0

    # Reset stores back to None/clean state for subsequent tests
    WorkflowRegistry.set_store(None)
    ToolRegistry.set_store(None)
    ModelRegistry.set_store(None)
