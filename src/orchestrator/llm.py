import json
import re
from typing import Any, Dict, List, Optional, Type
import httpx
from pydantic import BaseModel, Field, ConfigDict

from orchestrator.mcp import MCPTool


class LLMResponse(BaseModel):
    text: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)  # Format: [{"id": str, "name": str, "arguments": dict}]
    parsed_output: Optional[BaseModel] = None
    raw_response: Optional[Dict[str, Any]] = None


class LLM(BaseModel):
    provider: str = "mock"  # "openai", "anthropic", or "mock"
    model: str = "mock-model"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 4096

    model_config = ConfigDict(arbitrary_types_allowed=True)

    async def generate(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[MCPTool]] = None,
        response_format: Optional[Type[BaseModel]] = None
    ) -> LLMResponse:
        """Stateless generation call. Delegates to the respective provider backend."""
        if self.provider == "mock":
            return await self._generate_mock(messages, tools, response_format)
        elif self.provider == "openai":
            return await self._generate_openai(messages, tools, response_format)
        elif self.provider == "anthropic":
            return await self._generate_anthropic(messages, tools, response_format)
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

    async def _generate_mock(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[MCPTool]] = None,
        response_format: Optional[Type[BaseModel]] = None
    ) -> LLMResponse:
        """Mock LLM generator. Parses instructions from the last user message for deterministic testing.
        
        Supported patterns in last message:
        - "Return text: <message>"
        - "Call tool: <tool_name> <json_args>"
        - "Return JSON: <json_data>"
        """
        if not messages:
            return LLMResponse(text="Mock response: empty messages list.")
        
        last_msg = messages[-1].get("content", "")
        
        # Check tool call pattern: "Call tool: tool_name {"arg": val}"
        tool_call_match = re.search(r"Call tool:\s*(\w+)\s*(\{.*\})", last_msg, re.DOTALL)
        if tool_call_match:
            tool_name = tool_call_match.group(1)
            args_str = tool_call_match.group(2)
            try:
                args = json.loads(args_str)
            except json.JSONDecodeError:
                args = {}
            return LLMResponse(
                text=f"Mock calling tool {tool_name}",
                tool_calls=[{"id": "mock_call_1", "name": tool_name, "arguments": args}]
            )

        # Check JSON output pattern: "Return JSON: {"key": "val"}"
        json_match = re.search(r"Return JSON:\s*(\{.*\})", last_msg, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
            if response_format:
                try:
                    parsed = response_format.model_validate_json(json_str)
                    return LLMResponse(text=json_str, parsed_output=parsed)
                except Exception as e:
                    return LLMResponse(text=f"Mock error parsing JSON matching schema: {e}")
            return LLMResponse(text=json_str)

        # Check raw text pattern: "Return text: Hello world"
        text_match = re.search(r"Return text:\s*(.*)", last_msg, re.DOTALL)
        if text_match:
            return LLMResponse(text=text_match.group(1).strip())

        # Fallback default mock response
        return LLMResponse(text=f"Default mock response for: {last_msg}")

    async def _generate_openai(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[MCPTool]] = None,
        response_format: Optional[Type[BaseModel]] = None
    ) -> LLMResponse:
        """Call OpenAI Chat Completions API directly via httpx."""
        api_key = self.api_key or "dummy_key"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        # Inject tool schemas if tools are provided
        if tools:
            openai_tools = []
            for t in tools:
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema
                    }
                })
            payload["tools"] = openai_tools

        # Inject response format constraint if provided
        if response_format:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_format.__name__,
                    "schema": response_format.model_json_schema(),
                    "strict": True
                }
            }

        url = self.base_url or "https://api.openai.com/v1/chat/completions"
        if self.base_url and not url.endswith("/chat/completions"):
            url = url.rstrip("/") + "/chat/completions"
        async with httpx.AsyncClient() as client:
            response = await client.post(
                url,
                headers=headers,
                json=payload,
                timeout=60.0
            )
            response.raise_for_status()
            resp_data = response.json()
            
        choice = resp_data["choices"][0]
        message = choice["message"]
        
        # Parse text
        text = message.get("content")
        
        # Parse tool calls
        tool_calls = []
        if "tool_calls" in message:
            for tc in message["tool_calls"]:
                if tc["type"] == "function":
                    func = tc["function"]
                    try:
                        args = json.loads(func["arguments"])
                    except json.JSONDecodeError:
                        args = {}
                    tool_calls.append({
                        "id": tc["id"],
                        "name": func["name"],
                        "arguments": args
                    })

        # Parse structured output if requested
        parsed_output = None
        if response_format and text:
            try:
                parsed_output = response_format.model_validate_json(text)
            except Exception:
                pass

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            parsed_output=parsed_output,
            raw_response=resp_data
        )

    async def _generate_anthropic(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[MCPTool]] = None,
        response_format: Optional[Type[BaseModel]] = None
    ) -> LLMResponse:
        """Call Anthropic Messages API directly via httpx."""
        api_key = self.api_key
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }

        # Anthropic separates system prompt from messages list
        system_prompt = ""
        anthropic_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            else:
                # Map roles correctly (Anthropic expects 'user' or 'assistant')
                role = msg["role"]
                if role not in ["user", "assistant"]:
                    role = "user"
                anthropic_messages.append({
                    "role": role,
                    "content": msg["content"]
                })

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": anthropic_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature
        }
        if system_prompt:
            payload["system"] = system_prompt

        # Inject tool schemas if tools are provided
        if tools:
            anthropic_tools = []
            for t in tools:
                anthropic_tools.append({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema
                })
            payload["tools"] = anthropic_tools

        # Anthropic doesn't support a response_format direct equivalent for arbitrary models
        # as cleanly as OpenAI strict, so we inject formatting guidance in system prompt.
        if response_format:
            schema_instructions = (
                f"\n\nYou MUST return a JSON object conforming exactly to this JSON schema: "
                f"{json.dumps(response_format.model_json_schema())}. "
                f"Respond only with the JSON block, wrapped in raw text without markdown format."
            )
            if "system" in payload:
                payload["system"] += schema_instructions
            else:
                payload["system"] = schema_instructions

        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=payload,
                timeout=60.0
            )
            response.raise_for_status()
            resp_data = response.json()

        text = ""
        tool_calls = []
        for content_block in resp_data.get("content", []):
            if content_block["type"] == "text":
                text += content_block["text"]
            elif content_block["type"] == "tool_use":
                tool_calls.append({
                    "id": content_block["id"],
                    "name": content_block["name"],
                    "arguments": content_block["input"]
                })

        # Parse structured output if requested
        parsed_output = None
        if response_format and text:
            # Clean up potential markdown wrapper from response text
            cleaned_text = text.strip()
            if cleaned_text.startswith("```"):
                # strip out markdown triple backticks
                cleaned_text = re.sub(r"^```(?:json)?\n", "", cleaned_text)
                cleaned_text = re.sub(r"\n```$", "", cleaned_text)
            try:
                parsed_output = response_format.model_validate_json(cleaned_text)
            except Exception:
                pass

        return LLMResponse(
            text=text if text else None,
            tool_calls=tool_calls,
            parsed_output=parsed_output,
            raw_response=resp_data
        )


class ModelRegistry:
    _models: Dict[str, Dict[str, Any]] = {}
    _store: Optional[Any] = None

    @classmethod
    def set_store(cls, store: Any) -> None:
        """Sets the persistent database store."""
        cls._store = store
        # Sync default in-memory models to database
        if store is not None:
            for m_id, model in cls._models.items():
                if not store.get_model(m_id):
                    store.save_model(model)

    @classmethod
    def register(cls, model_data: Dict[str, Any]) -> None:
        """Registers a model profile description."""
        model_id = model_data.get("model_id")
        if not model_id:
            raise ValueError("Model configuration must have a 'model_id' field.")
        cls._models[model_id] = model_data
        if cls._store:
            cls._store.save_model(model_data)

    @classmethod
    def get(cls, model_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a model profile details."""
        if cls._store:
            model_info = cls._store.get_model(model_id)
            if model_info:
                return model_info
        return cls._models.get(model_id)

    @classmethod
    def list_all(cls) -> List[Dict[str, Any]]:
        """Returns all registered models."""
        if cls._store:
            return cls._store.list_models()
        return list(cls._models.values())


# Register default model profiles (1B, 3B, 8B, 14B, 32B, 70B sizes)
DEFAULT_MODELS = [
    {
        "model_id": "llama-1b",
        "provider": "mock",
        "version": "1.0",
        "capabilities": ["text"],
        "context_window": 4096,
        "cost": {"input": 0.0001, "output": 0.0001},
        "latency": 0.2
    },
    {
        "model_id": "llama-3b",
        "provider": "mock",
        "version": "1.0",
        "capabilities": ["text", "tools"],
        "context_window": 8192,
        "cost": {"input": 0.00015, "output": 0.0002},
        "latency": 0.3
    },
    {
        "model_id": "llama-8b",
        "provider": "mock",
        "version": "1.0",
        "capabilities": ["text", "tools"],
        "context_window": 131072,
        "cost": {"input": 0.0003, "output": 0.0006},
        "latency": 0.5
    },
    {
        "model_id": "llama-70b",
        "provider": "mock",
        "version": "1.0",
        "capabilities": ["text", "tools", "reasoning"],
        "context_window": 131072,
        "cost": {"input": 0.003, "output": 0.009},
        "latency": 1.5
    }
]

for m in DEFAULT_MODELS:
    ModelRegistry.register(m)

