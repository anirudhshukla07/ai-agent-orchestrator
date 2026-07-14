import os
import shutil
import pytest
from orchestrator.graph import TaskGraph
from orchestrator.node import InterpreterNode
from orchestrator.ledger import EventType
from orchestrator.artefact import ArtefactManager


@pytest.fixture(autouse=True)
def clean_artefacts():
    dirs = ["./test_failure_artefacts"]
    for d in dirs:
        if os.path.exists(d):
            shutil.rmtree(d)
    yield
    for d in dirs:
        if os.path.exists(d):
            shutil.rmtree(d)


@pytest.mark.asyncio
async def test_failure_propagation_aborts_downstream():
    # 1. Define a 3-node sequential graph where the first node fails
    config = {
        "name": "failure_workflow",
        "initial_input_keys": ["x"],
        "nodes": [
            {
                "id": "failing_node",
                "name": "Failing Node",
                "type": "interpreter",
                "code": "raise RuntimeError('Simulated node failure')",
                "dependencies": [],
                "inputs_mapping": {"x": "x"},
                "outputs_mapping": {"out_a": "out_a"}
            },
            {
                "id": "downstream_node_1",
                "name": "Downstream 1",
                "type": "interpreter",
                "code": "outputs = {'out_b': 2}",
                "dependencies": ["failing_node"],
                "inputs_mapping": {"out_a": "out_a"},
                "outputs_mapping": {"out_b": "out_b"}
            },
            {
                "id": "downstream_node_2",
                "name": "Downstream 2",
                "type": "interpreter",
                "code": "outputs = {'out_c': 3}",
                "dependencies": ["downstream_node_1"],
                "inputs_mapping": {"out_b": "out_b"},
                "outputs_mapping": {"out_c": "out_c"}
            }
        ]
    }
    
    graph = TaskGraph.from_config(config)
    art_manager = ArtefactManager(storage_dir="./test_failure_artefacts")
    
    # 2. Execute the graph
    ledger = await graph.execute(
        initial_state={"x": 1},
        artefact_manager=art_manager
    )
    
    # 3. Assertions
    # Failing node should have started and recorded ERROR
    started_events = [e for e in ledger.events if e.node_id == "failing_node" and e.event_type == EventType.NODE_STARTED]
    assert len(started_events) == 1
    
    error_events = [e for e in ledger.events if e.node_id == "failing_node" and e.event_type == EventType.ERROR]
    assert len(error_events) == 1
    assert "Process exited with code" in error_events[0].payload["error"]
    
    # Downstream nodes should have been skipped/aborted due to parent failure
    skipped_events = [e for e in ledger.events if e.event_type == EventType.NODE_SKIPPED]
    assert len(skipped_events) == 2
    
    # Check skipped event order and message
    assert skipped_events[0].node_id == "downstream_node_1"
    assert "Aborted: Upstream dependency failed" in skipped_events[0].payload["message"]
    
    assert skipped_events[1].node_id == "downstream_node_2"
    assert "Aborted: Upstream dependency failed" in skipped_events[1].payload["message"]
    
    # State should not contain any outputs from the downstream nodes
    assert "out_b" not in ledger.state
    assert "out_c" not in ledger.state
