import pytest
from typing import Dict, Any
from orchestrator.tools.registry import ToolRegistry, register_tool
from orchestrator.workflows.registry import WorkflowRegistry
from orchestrator.graph import TaskGraph
from orchestrator.ledger import Ledger
from orchestrator.artefact import ArtefactManager

# Define a mock tool for testing
@register_tool(
    name="test_registry_multiplier",
    description="Multiplies a value by 5."
)
def test_registry_multiplier(value: int) -> Dict[str, Any]:
    return {"result": value * 5}


def test_tool_registry_registration():
    # Verify the tool is registered under the correct name
    tool_instance = ToolRegistry.get("test_registry_multiplier")
    assert tool_instance is not None
    assert tool_instance.name == "test_registry_multiplier"
    assert "test_registry_multiplier" in ToolRegistry.list_all()

    # Verify we can execute the tool
    args = {"value": 10}
    res = tool_instance.validate_arguments(args)
    assert res == {"value": 10}


def test_workflow_registry_registration():
    config = {
        "name": "test_registry_workflow",
        "initial_input_keys": ["val"],
        "nodes": [
            {
                "id": "multiplier_node",
                "name": "Multiplier Service",
                "type": "service",
                "tool_name": "test_registry_multiplier",
                "inputs_mapping": {"value": "val"},
                "outputs_mapping": {"final_val": "result"},
                "dependencies": []
            }
        ]
    }

    # Register workflow
    WorkflowRegistry.register(config)

    # Verify registration list
    assert "test_registry_workflow" in WorkflowRegistry.list_all()

    # Compile the graph via the registry
    graph = WorkflowRegistry.get("test_registry_workflow")
    assert isinstance(graph, TaskGraph)
    assert graph.name == "test_registry_workflow"
    assert len(graph.nodes) == 1


@pytest.mark.asyncio
async def test_workflow_execution_with_registry_tools():
    # Make sure the workflow executes and retrieves the tool from the registry
    graph = WorkflowRegistry.get("test_registry_workflow")
    art_manager = ArtefactManager(storage_dir="./test_artefacts")

    # Run the graph leaving global_tools=None to force registry fallback resolution
    ledger = await graph.execute(
        initial_state={"val": 8},
        artefact_manager=art_manager,
        global_tools=None
    )

    assert ledger.state.get("final_val") == 40
    assert ledger.verify() is True
