from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ConfigDict

from orchestrator.llm import LLM, LLMResponse
from orchestrator.mcp import MCPTool


class Agent(BaseModel):
    name: str
    system_prompt: str
    constraints: List[str] = Field(default_factory=list)
    tools: List[MCPTool] = Field(default_factory=list)
    llm: LLM = Field(default_factory=LLM)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def build_system_message(self) -> Dict[str, str]:
        """Constructs the structured system prompt, incorporating persona and constraints."""
        constraints_block = ""
        if self.constraints:
            constraints_block = "\nConstraints & Rules:\n" + "\n".join(f"- {c}" for c in self.constraints)
        
        content = f"You are {self.name}.\n\n{self.system_prompt}\n{constraints_block}"
        return {"role": "system", "content": content}

    def build_history_messages(self, ledger_events: List[Any], inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Reconstructs the LLM conversation history from the ledger slice for this node's execution."""
        messages = []
        
        # 1. System Prompt
        messages.append(self.build_system_message())
        
        # 2. Starting execution input
        messages.append({
            "role": "user",
            "content": f"Execution started. Inputs:\n{self._serialize_data(inputs)}"
        })
        
        # 3. Replay events for this node (Thoughts, ToolCalls, ToolResponses)
        for event in ledger_events:
            # We only construct messages from THOUGHT, TOOL_CALL, and TOOL_RESPONSE
            if event.event_type.value == "thought":
                messages.append({
                    "role": "assistant",
                    "content": event.payload.get("thought", "")
                })
            elif event.event_type.value == "tool_call":
                # Convert to standard OpenAI tool call format
                tool_call = {
                    "id": event.payload.get("call_id"),
                    "type": "function",
                    "function": {
                        "name": event.payload.get("tool_name"),
                        "arguments": self._serialize_data(event.payload.get("arguments", {}))
                    }
                }
                messages.append({
                    "role": "assistant",
                    "content": event.payload.get("thought"),  # Keep thought text if present
                    "tool_calls": [tool_call]
                })
            elif event.event_type.value == "tool_response":
                # Convert to standard OpenAI tool response format
                messages.append({
                    "role": "tool",
                    "tool_call_id": event.payload.get("call_id"),
                    "name": event.payload.get("tool_name"),
                    "content": self._serialize_data(event.payload.get("result", ""))
                })
                
        return messages

    async def execute_step(
        self,
        ledger_events: List[Any],
        inputs: Dict[str, Any]
    ) -> LLMResponse:
        """Runs one LLM execution step based on current ledger history."""
        messages = self.build_history_messages(ledger_events, inputs)
        return await self.llm.generate(
            messages=messages,
            tools=self.tools
        )

    def _serialize_data(self, data: Any) -> str:
        """Helper to serialize payload data cleanly."""
        if isinstance(data, (dict, list)):
            return json_dump_string(data)
        return str(data)


def json_dump_string(data: Any) -> str:
    import json
    return json.dumps(data, sort_keys=True)
