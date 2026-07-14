from abc import ABC, abstractmethod
import asyncio
import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ConfigDict

from orchestrator.ledger import Ledger, EventType
from orchestrator.mcp import MCPTool
from orchestrator.agent import Agent
from orchestrator.interpreter import CodeInterpreter
from orchestrator.artefact import ArtefactManager


class Node(BaseModel, ABC):
    id: str
    name: str
    dependencies: List[str] = Field(default_factory=list)
    inputs_mapping: Dict[str, str] = Field(default_factory=dict)  # format: {local_key: global_key}
    outputs_mapping: Dict[str, str] = Field(default_factory=dict)  # format: {global_key: local_key}
    execution_condition: Optional[str] = None  # Format: python expression, e.g. "not is_trap"
    retries: int = 0
    retry_delay: float = 1.0
    timeout: Optional[float] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def should_execute(self, state: Dict[str, Any]) -> bool:
        """Evaluates execution_condition against the current state."""
        if not self.execution_condition:
            return True
        try:
            inputs = self.get_inputs(state)
            eval_globals = {"state": state, "inputs": inputs}
            eval_globals.update(state)
            return bool(eval(self.execution_condition, {"__builtins__": {}}, eval_globals))
        except Exception as e:
            raise ValueError(
                f"Failed to evaluate execution_condition '{self.execution_condition}' "
                f"for node '{self.id}': {e}"
            )

    def get_inputs(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Maps global state keys to node local input arguments."""
        if not self.inputs_mapping:
            return state
        
        inputs = {}
        for local_key, global_key in self.inputs_mapping.items():
            if global_key in state:
                inputs[local_key] = state[global_key]
            else:
                inputs[local_key] = state.get(local_key)
        return inputs

    def map_outputs(self, local_outputs: Dict[str, Any]) -> Dict[str, Any]:
        """Maps node local outputs to global state keys."""
        if not self.outputs_mapping:
            return local_outputs
        
        outputs = {}
        for global_key, local_key in self.outputs_mapping.items():
            if local_key in local_outputs:
                outputs[global_key] = local_outputs[local_key]
        return outputs

    @abstractmethod
    async def _execute_impl(
        self,
        ledger: Ledger,
        artefact_manager: ArtefactManager,
        global_tools: Dict[str, MCPTool]
    ) -> Ledger:
        """Subclass implementation of the node execution logic."""
        pass

    async def execute(
        self,
        ledger: Ledger,
        artefact_manager: ArtefactManager,
        global_tools: Dict[str, MCPTool]
    ) -> Ledger:
        """Executes the node logic wrapped with retry and timeout policies."""
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                if self.timeout is not None:
                    return await asyncio.wait_for(
                        self._execute_impl(ledger, artefact_manager, global_tools),
                        timeout=self.timeout
                    )
                else:
                    return await self._execute_impl(ledger, artefact_manager, global_tools)
            except asyncio.TimeoutError as te:
                last_error = te
                if attempt < self.retries:
                    await asyncio.sleep(self.retry_delay)
            except Exception as e:
                last_error = e
                if attempt < self.retries:
                    await asyncio.sleep(self.retry_delay)
        
        if last_error is not None:
            raise last_error
        raise RuntimeError("Unknown error in node execution wrapper.")


class AgentNode(Node):
    agent: Agent
    max_steps: int = 10

    async def _execute_impl(
        self,
        ledger: Ledger,
        artefact_manager: ArtefactManager,
        global_tools: Dict[str, MCPTool]
    ) -> Ledger:
        inputs = self.get_inputs(ledger.state)
        
        # Start node execution event
        node_ledger = ledger.append(
            EventType.NODE_STARTED,
            self.id,
            {"inputs": inputs}
        )

        for step in range(self.max_steps):
            # Get slice of events related to this node execution so far
            node_events = [e for e in node_ledger.events if e.node_id == self.id]
            
            # Request LLM step
            response = await self.agent.execute_step(node_events, inputs)
            
            # If LLM decides to call tools
            if response.tool_calls:
                if response.text:
                    node_ledger = node_ledger.append(
                        EventType.THOUGHT,
                        self.id,
                        {"thought": response.text}
                    )
                
                # Execute tool calls sequentially
                for tc in response.tool_calls:
                    call_id = tc["id"]
                    tool_name = tc["name"]
                    arguments = tc["arguments"]

                    node_ledger = node_ledger.append(
                        EventType.TOOL_CALL,
                        self.id,
                        {
                            "call_id": call_id,
                            "tool_name": tool_name,
                            "arguments": arguments
                        }
                    )

                    # Lookup tool
                    agent_tool = next((t for t in self.agent.tools if t.name == tool_name), None)
                    selected_tool = agent_tool or global_tools.get(tool_name)

                    if not selected_tool:
                        node_ledger = node_ledger.append(
                            EventType.TOOL_RESPONSE,
                            self.id,
                            {
                                "call_id": call_id,
                                "tool_name": tool_name,
                                "result": f"Error: Tool '{tool_name}' not found.",
                                "is_error": True
                            }
                        )
                    else:
                        try:
                            # Execute tool
                            result = await selected_tool.execute(arguments)
                            node_ledger = node_ledger.append(
                                EventType.TOOL_RESPONSE,
                                self.id,
                                {
                                    "call_id": call_id,
                                    "tool_name": tool_name,
                                    "result": result,
                                    "is_error": False
                                }
                            )
                        except Exception as e:
                            node_ledger = node_ledger.append(
                                EventType.TOOL_RESPONSE,
                                self.id,
                                {
                                    "call_id": call_id,
                                    "tool_name": tool_name,
                                    "result": f"Error running tool: {e}",
                                    "is_error": True
                                }
                            )
            else:
                # Terminal step reached (no tool calls)
                outputs = {}
                if response.parsed_output:
                    outputs = response.parsed_output.model_dump()
                elif response.text:
                    # Check if response text is JSON
                    text_strip = response.text.strip()
                    if text_strip.startswith("{") and text_strip.endswith("}"):
                        try:
                            outputs = json.loads(text_strip)
                        except Exception:
                            outputs = {"output": response.text}
                    else:
                        outputs = {"output": response.text}

                global_outputs = self.map_outputs(outputs)
                node_ledger = node_ledger.append(
                    EventType.NODE_COMPLETED,
                    self.id,
                    {
                        "outputs": global_outputs,
                        "local_outputs": outputs
                    }
                )
                return node_ledger

        # Reached limit without completion
        node_ledger = node_ledger.append(
            EventType.ERROR,
            self.id,
            {"error": "Agent node reached maximum reasoning steps before outputting final state."}
        )
        return node_ledger


class InterpreterNode(Node):
    interpreter: CodeInterpreter = Field(default_factory=CodeInterpreter)
    code: str

    async def _execute_impl(
        self,
        ledger: Ledger,
        artefact_manager: ArtefactManager,
        global_tools: Dict[str, MCPTool]
    ) -> Ledger:
        inputs = self.get_inputs(ledger.state)
        
        node_ledger = ledger.append(
            EventType.NODE_STARTED,
            self.id,
            {"inputs": inputs}
        )

        # Offload execution to a separate thread to keep event loop free
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            self.interpreter.execute,
            self.code,
            inputs
        )

        if result.exit_code != 0:
            node_ledger = node_ledger.append(
                EventType.ERROR,
                self.id,
                {
                    "error": result.error or "Code interpreter execution failed.",
                    "stderr": result.stderr,
                    "stdout": result.stdout
                }
            )
        else:
            global_outputs = self.map_outputs(result.outputs)
            
            # Track stdout if any
            if result.stdout:
                stdout_art = artefact_manager.save_artefact(
                    name=f"node_{self.id}_stdout.txt",
                    node_id=self.id,
                    content=result.stdout,
                    content_type="text/plain"
                )
                global_outputs["stdout_artefact"] = stdout_art.path
                
            node_ledger = node_ledger.append(
                EventType.NODE_COMPLETED,
                self.id,
                {
                    "outputs": global_outputs,
                    "local_outputs": result.outputs,
                    "stdout": result.stdout
                }
            )
            
        return node_ledger


class GraphNode(Node):
    # Declarative YAML workflow configurations dict to initialize TaskGraph
    graph_config: Dict[str, Any]

    async def _execute_impl(
        self,
        ledger: Ledger,
        artefact_manager: ArtefactManager,
        global_tools: Dict[str, MCPTool]
    ) -> Ledger:
        # Import TaskGraph dynamically to avoid circular import loops
        from orchestrator.graph import TaskGraph
        
        inputs = self.get_inputs(ledger.state)
        node_ledger = ledger.append(
            EventType.NODE_STARTED,
            self.id,
            {"inputs": inputs}
        )
        
        # Instantiate sub-graph
        sub_graph = TaskGraph.from_config(self.graph_config)
        
        # Execute sub-graph, starting with inputs as sub-graph's initial state
        # The sub-graph runs with isolated ledger/state checkpointing,
        # but shares the artefact manager and global tools!
        try:
            sub_ledger = await sub_graph.execute(
                initial_state=inputs,
                artefact_manager=artefact_manager,
                global_tools=global_tools
            )
            
            # Verify sub-graph completed successfully (last node completed)
            # Map sub-graph final outputs
            final_outputs = sub_ledger.state
            global_outputs = self.map_outputs(final_outputs)
            
            node_ledger = node_ledger.append(
                EventType.NODE_COMPLETED,
                self.id,
                {
                    "outputs": global_outputs,
                    "local_outputs": final_outputs
                }
            )
        except Exception as e:
            node_ledger = node_ledger.append(
                EventType.ERROR,
                self.id,
                {"error": f"Nested graph execution failed: {e}"}
            )
            
        return node_ledger


class ServiceNode(Node):
    tool_name: str

    async def _execute_impl(
        self,
        ledger: Ledger,
        artefact_manager: ArtefactManager,
        global_tools: Dict[str, MCPTool]
    ) -> Ledger:
        inputs = self.get_inputs(ledger.state)
        
        node_ledger = ledger.append(
            EventType.NODE_STARTED,
            self.id,
            {"inputs": inputs}
        )
        
        selected_tool = global_tools.get(self.tool_name)
        if not selected_tool:
            node_ledger = node_ledger.append(
                EventType.ERROR,
                self.id,
                {"error": f"Service execution failed: Tool '{self.tool_name}' not found."}
            )
            return node_ledger
            
        try:
            result = await selected_tool.execute(inputs)
            
            outputs = result if isinstance(result, dict) else {"result": result}
            global_outputs = self.map_outputs(outputs)
            
            node_ledger = node_ledger.append(
                EventType.NODE_COMPLETED,
                self.id,
                {
                    "outputs": global_outputs,
                    "local_outputs": outputs
                }
            )
        except Exception as e:
            node_ledger = node_ledger.append(
                EventType.ERROR,
                self.id,
                {"error": f"Service execution error: {e}"}
            )
            
        return node_ledger

