import pytest
from orchestrator.agent import Agent
from orchestrator.llm import LLM
from orchestrator.ledger import Ledger, EventType
from orchestrator.mcp import tool


@pytest.mark.asyncio
async def test_agent_history_construction():
    # Define a simple tool
    @tool()
    def get_weather(location: str) -> str:
        return "sunny"

    agent = Agent(
        name="WeatherBot",
        system_prompt="Help the user with weather.",
        constraints=["Be concise", "No speculation"],
        tools=[get_weather],
        llm=LLM(provider="mock")
    )
    
    # Check system prompt building
    sys_msg = agent.build_system_message()
    assert sys_msg["role"] == "system"
    assert "WeatherBot" in sys_msg["content"]
    assert "Be concise" in sys_msg["content"]
    
    # Let's populate a fake ledger event sequence
    ledger = Ledger()
    # 1. Thought
    ledger = ledger.append(EventType.THOUGHT, "weather_node", {"thought": "I need to check Seattle weather."})
    # 2. Tool call
    ledger = ledger.append(EventType.TOOL_CALL, "weather_node", {
        "call_id": "c_1",
        "tool_name": "get_weather",
        "arguments": {"location": "Seattle"}
    })
    # 3. Tool response
    ledger = ledger.append(EventType.TOOL_RESPONSE, "weather_node", {
        "call_id": "c_1",
        "tool_name": "get_weather",
        "result": "rainy"
    })
    
    inputs = {"location": "Seattle"}
    messages = agent.build_history_messages(ledger.events, inputs)
    
    # We expect:
    # 0: System message
    # 1: User message with inputs
    # 2: Thought assistant message
    # 3: Tool call assistant message
    # 4: Tool response tool message
    assert len(messages) == 5
    assert messages[0]["role"] == "system"
    assert "inputs" in messages[1]["content"].lower()
    
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "I need to check Seattle weather."
    
    assert messages[3]["role"] == "assistant"
    assert "tool_calls" in messages[3]
    assert messages[3]["tool_calls"][0]["function"]["name"] == "get_weather"
    
    assert messages[4]["role"] == "tool"
    assert messages[4]["tool_call_id"] == "c_1"
    assert "rainy" in messages[4]["content"]
