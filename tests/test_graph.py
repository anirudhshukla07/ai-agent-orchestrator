import asyncio
import os
import shutil
import pytest
from orchestrator.graph import TaskGraph
from orchestrator.node import InterpreterNode, GraphNode
from orchestrator.ledger import EventType
from orchestrator.artefact import ArtefactManager


@pytest.fixture(autouse=True)
def clean_artefacts():
    # Setup / teardown directories
    dirs = ["./test_artefacts", "./nested_artefacts"]
    for d in dirs:
        if os.path.exists(d):
            shutil.rmtree(d)
    yield
    for d in dirs:
        if os.path.exists(d):
            shutil.rmtree(d)


def test_graph_compilation_dag_and_contract_validation():
    # Cyclic graph detection
    config_cycle = {
        "name": "cyclic_workflow",
        "initial_input_keys": ["x"],
        "nodes": [
            {
                "id": "node_1",
                "name": "Node 1",
                "type": "interpreter",
                "code": "outputs = {'a': 1}",
                "dependencies": ["node_2"],
                "inputs_mapping": {"x": "x"},
                "outputs_mapping": {"a": "a"}
            },
            {
                "id": "node_2",
                "name": "Node 2",
                "type": "interpreter",
                "code": "outputs = {'b': 2}",
                "dependencies": ["node_1"],
                "inputs_mapping": {"a": "a"},
                "outputs_mapping": {"b": "b"}
            }
        ]
    }
    graph_cycle = TaskGraph.from_config(config_cycle)
    with pytest.raises(ValueError, match="Cyclic dependency"):
        graph_cycle.compile()

    # Missing contract mapping detection
    config_missing_contract = {
        "name": "missing_contract",
        "initial_input_keys": ["x"],
        "nodes": [
            {
                "id": "node_1",
                "name": "Node 1",
                "type": "interpreter",
                "code": "outputs = {'result': inputs['y']}",
                "dependencies": [],
                # 'y' is mapped to global key 'y', but 'y' is NOT in initial_input_keys!
                "inputs_mapping": {"y": "y"},
                "outputs_mapping": {"result": "result"}
            }
        ]
    }
    graph_missing = TaskGraph.from_config(config_missing_contract)
    with pytest.raises(ValueError, match="Contract Validation Failure"):
        graph_missing.compile()


@pytest.mark.asyncio
async def test_graph_sequential_execution():
    config = {
        "name": "sequential_workflow",
        "initial_input_keys": ["x"],
        "nodes": [
            {
                "id": "add_one",
                "name": "Add One",
                "type": "interpreter",
                "code": "outputs = {'cleaned_x': inputs['x'] + 1}",
                "dependencies": [],
                "inputs_mapping": {"x": "x"},
                "outputs_mapping": {"cleaned_x": "cleaned_x"}
            },
            {
                "id": "multiply_three",
                "name": "Multiply Three",
                "type": "interpreter",
                "code": "outputs = {'result': inputs['cleaned_x'] * 3}",
                "dependencies": ["add_one"],
                "inputs_mapping": {"cleaned_x": "cleaned_x"},
                "outputs_mapping": {"final_result": "result"}
            }
        ]
    }
    
    graph = TaskGraph.from_config(config)
    art_manager = ArtefactManager(storage_dir="./test_artefacts")
    
    ledger = await graph.execute(
        initial_state={"x": 10},
        artefact_manager=art_manager,
        global_tools={}
    )
    
    assert ledger.state == {"cleaned_x": 11, "final_result": 33}
    assert ledger.verify() is True
    
    # Check that events were appended sequentially
    event_types = [e.event_type for e in ledger.events]
    assert event_types == [
        EventType.NODE_STARTED,  # add_one
        EventType.NODE_COMPLETED,
        EventType.NODE_STARTED,  # multiply_three
        EventType.NODE_COMPLETED
    ]


@pytest.mark.asyncio
async def test_graph_parallel_concurrency_and_read_isolation():
    # Node A and Node B run in parallel.
    # Each sleeps for 0.3s. Node C runs after both.
    config = {
        "name": "parallel_workflow",
        "initial_input_keys": ["start_val"],
        "nodes": [
            {
                "id": "node_a",
                "name": "Node A",
                "type": "interpreter",
                "code": """
import time
time.sleep(0.3)
# Try checking if inputs has 'b' from parallel Node B (should NOT see it because of isolation)
b_seen = 'b' in inputs
outputs = {'a': inputs['start_val'] + 10, 'node_a_saw_b': b_seen}
""",
                "dependencies": [],
                "inputs_mapping": {"start_val": "start_val"},
                "outputs_mapping": {"val_a": "a", "node_a_saw_b": "node_a_saw_b"}
            },
            {
                "id": "node_b",
                "name": "Node B",
                "type": "interpreter",
                "code": """
import time
time.sleep(0.3)
# Try checking if inputs has 'a' from parallel Node A (should NOT see it because of isolation)
a_seen = 'a' in inputs
outputs = {'b': inputs['start_val'] + 20, 'node_b_saw_a': a_seen}
""",
                "dependencies": [],
                "inputs_mapping": {"start_val": "start_val"},
                "outputs_mapping": {"val_b": "b", "node_b_saw_a": "node_b_saw_a"}
            },
            {
                "id": "node_c",
                "name": "Node C",
                "type": "interpreter",
                "code": "outputs = {'result': inputs['a'] + inputs['b']}",
                "dependencies": ["node_a", "node_b"],
                "inputs_mapping": {"a": "val_a", "b": "val_b"},
                "outputs_mapping": {"final_result": "result"}
            }
        ]
    }

    graph = TaskGraph.from_config(config)
    art_manager = ArtefactManager(storage_dir="./test_artefacts")

    start_time = asyncio.get_event_loop().time()
    ledger = await graph.execute(
        initial_state={"start_val": 100},
        artefact_manager=art_manager,
        global_tools={}
    )
    end_time = asyncio.get_event_loop().time()
    
    execution_time = end_time - start_time
    
    # If they ran in parallel, the total execution time should be ~0.3-0.5s.
    # If they ran sequentially, it would be >= 0.6s.
    assert execution_time < 0.6, f"Execution took too long ({execution_time}s), parallel concurrency failed."
    
    # Check states
    assert ledger.state["val_a"] == 110
    assert ledger.state["val_b"] == 120
    assert ledger.state["final_result"] == 230
    
    # Check read isolation: Node A should NOT have seen Node B's outputs and vice versa!
    assert ledger.state["node_a_saw_b"] is False
    assert ledger.state["node_b_saw_a"] is False
    assert ledger.verify() is True


@pytest.mark.asyncio
async def test_nested_graph_node_execution():
    sub_graph_config = {
        "name": "sub_workflow",
        "initial_input_keys": ["inner_x"],
        "nodes": [
            {
                "id": "sub_node",
                "name": "Sub Node",
                "type": "interpreter",
                "code": "outputs = {'inner_y': inputs['inner_x'] * 10}",
                "dependencies": [],
                "inputs_mapping": {"inner_x": "inner_x"},
                "outputs_mapping": {"inner_y": "inner_y"}
            }
        ]
    }
    
    parent_config = {
        "name": "parent_workflow",
        "initial_input_keys": ["outer_x"],
        "nodes": [
            {
                "id": "nested_graph_run",
                "name": "Nested Graph Run",
                "type": "graph",
                "graph_config": sub_graph_config,
                "dependencies": [],
                "inputs_mapping": {"inner_x": "outer_x"},
                "outputs_mapping": {"outer_y": "inner_y"}
            }
        ]
    }

    graph = TaskGraph.from_config(parent_config)
    art_manager = ArtefactManager(storage_dir="./test_artefacts")
    
    ledger = await graph.execute(
        initial_state={"outer_x": 5},
        artefact_manager=art_manager,
        global_tools={}
    )
    
    assert ledger.state == {"outer_y": 50}
    assert ledger.verify() is True


@pytest.mark.asyncio
async def test_graph_as_tool_composition():
    sub_graph_config = {
        "name": "math_tool_workflow",
        "initial_input_keys": ["num"],
        "nodes": [
            {
                "id": "calc",
                "name": "Calculator",
                "type": "interpreter",
                "code": "outputs = {'res': inputs['num'] + 5}",
                "dependencies": [],
                "inputs_mapping": {"num": "num"},
                "outputs_mapping": {"res": "res"}
            }
        ]
    }
    
    sub_graph = TaskGraph.from_config(sub_graph_config)
    sub_graph_tool = sub_graph.to_tool()
    
    # Let's run this tool directly to check
    tool_result = await sub_graph_tool.execute({"num": 20})
    assert tool_result == {"res": 25}


@pytest.mark.asyncio
async def test_graph_conditional_execution():
    config = {
        "name": "conditional_workflow",
        "initial_input_keys": ["x", "is_trap"],
        "nodes": [
            {
                "id": "node_runs",
                "name": "Node Runs",
                "type": "interpreter",
                "code": "outputs = {'a': inputs['x'] + 1}",
                "dependencies": [],
                "execution_condition": "not is_trap",
                "inputs_mapping": {"x": "x"},
                "outputs_mapping": {"a": "a"}
            },
            {
                "id": "node_skips",
                "name": "Node Skips",
                "type": "interpreter",
                "code": "outputs = {'b': 20}",
                "dependencies": [],
                "execution_condition": "is_trap",
                "inputs_mapping": {},
                "outputs_mapping": {"b": "b"}
            }
        ]
    }
    
    graph = TaskGraph.from_config(config)
    art_manager = ArtefactManager(storage_dir="./test_artefacts")
    
    # Scenario A: is_trap is False -> node_runs should execute, node_skips should be skipped
    ledger_a = await graph.execute(
        initial_state={"x": 10, "is_trap": False},
        artefact_manager=art_manager,
        global_tools={}
    )
    
    assert ledger_a.state.get("a") == 11
    assert "b" not in ledger_a.state
    skipped_events_a = [e for e in ledger_a.events if e.event_type == EventType.NODE_SKIPPED]
    assert len(skipped_events_a) == 1
    assert skipped_events_a[0].node_id == "node_skips"

    # Scenario B: is_trap is True -> node_runs should be skipped, node_skips should execute
    ledger_b = await graph.execute(
        initial_state={"x": 10, "is_trap": True},
        artefact_manager=art_manager,
        global_tools={}
    )
    
    assert "a" not in ledger_b.state
    assert ledger_b.state.get("b") == 20
    skipped_events_b = [e for e in ledger_b.events if e.event_type == EventType.NODE_SKIPPED]
    assert len(skipped_events_b) == 1
    assert skipped_events_b[0].node_id == "node_runs"
