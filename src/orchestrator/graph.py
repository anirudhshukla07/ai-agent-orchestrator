import asyncio
import inspect
from graphlib import TopologicalSorter, CycleError
from typing import Any, Dict, List, Set, Tuple, Optional
from pydantic import BaseModel, Field, ConfigDict

from orchestrator.ledger import Ledger, EventType
from orchestrator.mcp import MCPTool
from orchestrator.node import Node, AgentNode, InterpreterNode, GraphNode, ServiceNode
from orchestrator.artefact import ArtefactManager


class TaskGraph(BaseModel):
    name: str
    nodes: Dict[str, Node] = Field(default_factory=dict)
    initial_input_keys: List[str] = Field(default_factory=list)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def compile(self) -> None:
        """Compiles the task graph. Validates DAG structure and input/output contracts."""
        # 1. Validate DAG structure (detect cycles)
        ts = TopologicalSorter()
        for node_id, node in self.nodes.items():
            ts.add(node_id, *node.dependencies)
        
        try:
            order = list(ts.static_order())
        except CycleError as e:
            raise ValueError(f"Graph Compilation Failure: Cyclic dependency detected: {e}")

        # 2. Validate input/output contracts
        available_keys = set(self.initial_input_keys)
        produced_keys = {}

        for node_id in order:
            node = self.nodes[node_id]
            
            # Check inputs
            for local_key, global_key in node.inputs_mapping.items():
                if global_key not in available_keys and global_key not in produced_keys:
                    raise ValueError(
                        f"Contract Validation Failure in node '{node_id}': "
                        f"Requires input key '{global_key}' (mapped to local '{local_key}'), "
                        f"but it is not provided by initial inputs or any upstream ancestor nodes."
                    )
            
            # Track outputs
            for global_key in node.outputs_mapping.keys():
                produced_keys[global_key] = node_id

    def get_ancestors(self, node_id: str) -> Set[str]:
        """Returns all transitive upstream dependencies of a node."""
        ancestors = set()
        queue = list(self.nodes[node_id].dependencies)
        while queue:
            current = queue.pop(0)
            if current not in ancestors:
                ancestors.add(current)
                queue.extend(self.nodes[current].dependencies)
        return ancestors

    def get_isolated_state_for_node(
        self,
        node: Node,
        ledger: Ledger,
        initial_state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Aggregates state by replaying ledger events ONLY for ancestor nodes of the given node."""
        ancestors = self.get_ancestors(node.id)
        
        # Start with graph initial state
        isolated_state = dict(initial_state)
        
        # Replay only outputs from completed ancestor nodes
        for event in ledger.events:
            if event.event_type == EventType.NODE_COMPLETED and event.node_id in ancestors:
                outputs = event.payload.get("outputs", {})
                if isinstance(outputs, dict):
                    isolated_state.update(outputs)
        return isolated_state

    async def _merge_events(self, master_ledger: Ledger, local_ledger: Ledger, start_index: int) -> Ledger:
        """Sequentially appends events generated during isolated node execution to the master ledger."""
        new_events = local_ledger.get_slice(start_index)
        for event in new_events:
            master_ledger = master_ledger.append(
                event.event_type,
                event.node_id,
                event.payload
            )
        return master_ledger

    async def execute(
        self,
        initial_state: Dict[str, Any],
        artefact_manager: ArtefactManager,
        global_tools: Optional[Dict[str, MCPTool]] = None,
        on_ledger_update: Optional[Any] = None,
        resume_ledger: Optional[Ledger] = None
    ) -> Ledger:
        """Asynchronously executes the Task Graph following topological dependencies."""
        # Resolve global tools from registry if not provided
        if global_tools is None:
            from orchestrator.tools.registry import ToolRegistry
            global_tools = ToolRegistry.list_all()
        # Compile/validate first
        self.compile()

        ts = TopologicalSorter()
        for node_id, node in self.nodes.items():
            ts.add(node_id, *node.dependencies)
        
        ts.prepare()
        
        master_ledger = Ledger()
        completed_nodes = set()
        failed_nodes = set()

        if resume_ledger is not None:
            # Reconstruct clean events by removing trailing ERROR events
            clean_events = []
            for event in resume_ledger.events:
                if event.event_type != EventType.ERROR:
                    clean_events.append(event)
            
            # Rebuild the master ledger
            for event in clean_events:
                master_ledger = master_ledger.append(
                    event.event_type,
                    event.node_id,
                    event.payload
                )
            
            for event in master_ledger.events:
                if event.event_type in (EventType.NODE_COMPLETED, EventType.NODE_SKIPPED):
                    completed_nodes.add(event.node_id)
            
            # Reconstruct initial_state to include historical updates
            initial_state = {**initial_state, **master_ledger.state}

        running_tasks = {}  # Format: {async_task: (node_id, local_start_index)}

        # Validate that all required initial inputs are present
        for key in self.initial_input_keys:
            if key not in initial_state:
                raise ValueError(f"Execution Error: Missing required initial input key '{key}'")

        while ts.is_active():
            # Spawn any ready nodes recursively to handle skipped nodes unlocking descendants
            while True:
                ready_nodes = ts.get_ready()
                if not ready_nodes:
                    break
                for node_id in ready_nodes:
                    node = self.nodes[node_id]
                    
                    # If any upstream ancestor failed, abort this node
                    ancestors = self.get_ancestors(node_id)
                    if failed_nodes.intersection(ancestors):
                        master_ledger = master_ledger.append(
                            EventType.NODE_SKIPPED,
                            node_id,
                            {"message": "Aborted: Upstream dependency failed."}
                        )
                        failed_nodes.add(node_id)
                        ts.done(node_id)
                        
                        if on_ledger_update:
                            if inspect.iscoroutinefunction(on_ledger_update):
                                await on_ledger_update(master_ledger)
                            else:
                                on_ledger_update(master_ledger)
                        continue
                    
                    # If resuming and node has already completed, mark done in ts and bypass execution
                    if resume_ledger is not None and node_id in completed_nodes:
                        ts.done(node_id)
                        continue
                    
                    # Check execution condition
                    try:
                        eval_state = {**initial_state, **master_ledger.state}
                        should_run = node.should_execute(eval_state)
                    except Exception as e:
                        master_ledger = master_ledger.append(
                            EventType.ERROR,
                            node_id,
                            {"error": f"Condition Evaluation Failure: {e}"}
                        )
                        failed_nodes.add(node_id)
                        ts.done(node_id)
                        continue

                    if not should_run:
                        master_ledger = master_ledger.append(
                            EventType.NODE_SKIPPED,
                            node_id,
                            {"message": f"Node skipped due to condition: {node.execution_condition}"}
                        )
                        ts.done(node_id)
                        continue

                    # Construct isolated read state containing only updates from its ancestors
                    isolated_state = self.get_isolated_state_for_node(node, master_ledger, initial_state)
                    
                    # Initialize local ledger starting snapshot
                    local_ledger = Ledger(
                        events=master_ledger.events,
                        state=isolated_state,
                        checkpoints=master_ledger.checkpoints
                    )
                    
                    # Start task execution
                    task = asyncio.create_task(
                        node.execute(local_ledger, artefact_manager, global_tools)
                    )
                    running_tasks[task] = (node_id, len(master_ledger.events))

            if not running_tasks:
                break

            # Wait for the next node execution to finish
            done, _ = await asyncio.wait(
                running_tasks.keys(),
                return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                node_id, start_idx = running_tasks.pop(task)
                try:
                    local_ledger_result = task.result()
                    
                    # Merge local events into master ledger
                    master_ledger = await self._merge_events(
                        master_ledger,
                        local_ledger_result,
                        start_idx
                    )
                    
                    # Check if node recorded an ERROR event
                    node_events = [e for e in local_ledger_result.events if e.node_id == node_id]
                    if any(e.event_type == EventType.ERROR for e in node_events):
                        failed_nodes.add(node_id)
                    
                    if on_ledger_update:
                        if inspect.iscoroutinefunction(on_ledger_update):
                            await on_ledger_update(master_ledger)
                        else:
                            on_ledger_update(master_ledger)
                    
                    # Mark node as finished in topological sorter
                    ts.done(node_id)
                except Exception as e:
                    # Capture runtime crash event
                    master_ledger = master_ledger.append(
                        EventType.ERROR,
                        node_id,
                        {"error": f"Runtime Crash: {e}"}
                    )
                    failed_nodes.add(node_id)
                    
                    if on_ledger_update:
                        if inspect.iscoroutinefunction(on_ledger_update):
                            await on_ledger_update(master_ledger)
                        else:
                            on_ledger_update(master_ledger)
                            
                    ts.done(node_id)

        # Verify ledger state integrity
        if not master_ledger.verify():
            raise RuntimeError("Ledger Verification Failed: Hash chain state compromised during execution.")

        return master_ledger

    def to_tool(self) -> MCPTool:
        """Exposes the TaskGraph as a Standard MCPTool for hierarchical nesting."""
        from pydantic import create_model
        from orchestrator.mcp import FunctionTool

        properties = {key: {"type": "string"} for key in self.initial_input_keys}
        input_schema = {
            "type": "object",
            "properties": properties,
            "required": self.initial_input_keys
        }

        async def execute_graph(**kwargs) -> Dict[str, Any]:
            # Run this graph as a tool
            # Set up temporary storage for nested graph runs
            art_manager = ArtefactManager(storage_dir="./nested_artefacts")
            ledger = await self.execute(
                initial_state=kwargs,
                artefact_manager=art_manager,
                global_tools={}
            )
            # Check for error events in ledger
            errors = [e for e in ledger.events if e.event_type == EventType.ERROR]
            if errors:
                raise RuntimeError(f"Workflow execution failed: {errors[0].payload.get('error')}")
            return ledger.state

        # Create validation model dynamically
        fields = {key: (Any, ...) for key in self.initial_input_keys}
        validation_model = create_model(f"{self.name.title().replace('_', '')}Arguments", **fields)

        return FunctionTool(
            name=self.name,
            description=f"Task Graph Workflow Tool: Executes the '{self.name}' pipeline.",
            input_schema=input_schema,
            func=execute_graph,
            validation_model=validation_model
        )

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TaskGraph":
        """Loads and compiles a TaskGraph from a dictionary configuration."""
        name = config.get("name", "unnamed_graph")
        initial_input_keys = config.get("initial_input_keys", [])
        
        nodes = {}
        for node_data in config.get("nodes", []):
            node_id = node_data.get("id")
            node_type = node_data.get("type")
            
            data = dict(node_data)
            if "type" in data:
                del data["type"]

            if node_type == "agent":
                if isinstance(data.get("agent"), dict):
                    from orchestrator.agent import Agent
                    from orchestrator.llm import LLM
                    agent_data = dict(data["agent"])
                    if isinstance(agent_data.get("llm"), dict):
                        agent_data["llm"] = LLM(**agent_data["llm"])
                    
                    # Convert agent tools if specified as dicts
                    if "tools" in agent_data:
                        # For simplicity, assumed tools in nested config are pre-resolved or empty
                        agent_data["tools"] = []
                        
                    data["agent"] = Agent(**agent_data)
                nodes[node_id] = AgentNode(**data)

            elif node_type == "interpreter":
                if isinstance(data.get("interpreter"), dict):
                    data["interpreter"] = CodeInterpreter(**data["interpreter"])
                nodes[node_id] = InterpreterNode(**data)

            elif node_type == "graph":
                nodes[node_id] = GraphNode(**data)

            elif node_type == "service":
                nodes[node_id] = ServiceNode(**data)

            else:
                raise ValueError(f"Unknown node type: {node_type}")

        return cls(name=name, nodes=nodes, initial_input_keys=initial_input_keys)
