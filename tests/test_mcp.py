import pytest
from pydantic import ValidationError
from orchestrator.mcp import tool, MCPTool


@pytest.mark.asyncio
async def test_mcp_sync_tool():
    @tool(description="A test synchronous adder tool")
    def add(a: int, b: int = 10) -> int:
        """Adds a and b."""
        return a + b

    assert isinstance(add, MCPTool)
    assert add.name == "add"
    assert add.description == "A test synchronous adder tool"
    
    # Check generated JSON schema
    schema = add.input_schema
    assert schema["type"] == "object"
    assert "a" in schema["properties"]
    assert "b" in schema["properties"]
    assert schema["properties"]["a"]["type"] == "integer"
    assert schema["properties"]["b"]["type"] == "integer"
    assert schema["required"] == ["a"]

    # Test validation
    validated = add.validate_arguments({"a": 5})
    assert validated == {"a": 5, "b": 10}

    with pytest.raises(ValidationError):
        add.validate_arguments({"b": 5}) # missing required 'a'

    # Test execution
    res = await add.execute({"a": 5})
    assert res == 15

    res = await add.execute({"a": 5, "b": 20})
    assert res == 25


@pytest.mark.asyncio
async def test_mcp_async_tool():
    @tool()
    async def greet(name: str, shout: bool = False) -> str:
        """Greets the user by name, optionally shouting."""
        msg = f"Hello, {name}!"
        return msg.upper() if shout else msg

    assert greet.name == "greet"
    assert greet.description == "Greets the user by name, optionally shouting."
    assert greet.input_schema["required"] == ["name"]

    # Executing async function
    res = await greet.execute({"name": "Alice"})
    assert res == "Hello, Alice!"

    res = await greet.execute({"name": "Bob", "shout": True})
    assert res == "HELLO, BOB!"
