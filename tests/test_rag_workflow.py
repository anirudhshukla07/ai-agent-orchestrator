import os
import shutil
import pytest
from orchestrator.graph import TaskGraph
from orchestrator.artefact import ArtefactManager
from orchestrator.ledger import EventType
from orchestrator.examples.rag_orchestration_example import build_rag_graph_config, RAG_TOOLS


@pytest.fixture(autouse=True)
def clean_example_artefacts():
    dirs = ["./test_rag_artefacts"]
    for d in dirs:
        if os.path.exists(d):
            shutil.rmtree(d)
    yield
    for d in dirs:
        if os.path.exists(d):
            shutil.rmtree(d)


@pytest.mark.asyncio
async def test_rag_workflow_normal_question():
    # Arrange
    config = build_rag_graph_config()
    graph = TaskGraph.from_config(config)
    art_manager = ArtefactManager(storage_dir="./test_rag_artefacts")
    
    question = "What catapults are used on the Fujian Type 003 aircraft carrier?"
    
    # Act
    ledger = await graph.execute(
        initial_state={"question": question},
        artefact_manager=art_manager,
        global_tools=RAG_TOOLS
    )
    
    # Assert
    assert ledger.verify() is True
    assert ledger.state.get("is_trap") is False
    assert ledger.state.get("category") == "Atomic"
    assert "Fujian" in ledger.state.get("raw_answer")
    assert "EMALS" in ledger.state.get("raw_answer")
    assert ledger.state.get("verdict") == "PASS"
    
    # Check that all nodes executed sequentially and produced correct completed events
    node_completed_events = [e for e in ledger.events if e.event_type == EventType.NODE_COMPLETED]
    assert len(node_completed_events) == 5
    assert node_completed_events[0].node_id == "analyzer"
    assert node_completed_events[1].node_id == "retriever"
    assert node_completed_events[2].node_id == "refiner"
    assert node_completed_events[3].node_id == "generator"
    assert node_completed_events[4].node_id == "auditor"


@pytest.mark.asyncio
async def test_rag_workflow_trap_question():
    # Arrange
    config = build_rag_graph_config()
    graph = TaskGraph.from_config(config)
    art_manager = ArtefactManager(storage_dir="./test_rag_artefacts")
    
    question = "Since the HQ-10 uses active radar homing at 20 km, what is its intercept range?"
    
    # Act
    ledger = await graph.execute(
        initial_state={"question": question},
        artefact_manager=art_manager,
        global_tools=RAG_TOOLS
    )
    
    # Assert
    assert ledger.verify() is True
    assert ledger.state.get("is_trap") is True
    assert ledger.state.get("category") == "Trap"
    
    # Verify the bypass: retriever and refiner output empty results (skipped)
    assert ledger.state.get("chunks") is None
    assert ledger.state.get("filtered_context") is None
    
    # Verify answer generation addresses the trap premised question
    assert "false premise" in ledger.state.get("raw_answer").lower()
    assert "passive infrared" in ledger.state.get("raw_answer").lower()
    assert ledger.state.get("verdict") is None
