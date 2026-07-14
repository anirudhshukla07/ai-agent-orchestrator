import pytest
from pydantic import BaseModel
from orchestrator.llm import LLM, LLMResponse


class DummySchema(BaseModel):
    name: str
    age: int


@pytest.mark.asyncio
async def test_llm_mock_text():
    llm = LLM(provider="mock")
    
    # Check default fallback
    resp = await llm.generate([{"role": "user", "content": "hello"}])
    assert "Default mock response" in resp.text
    
    # Check text directive
    resp = await llm.generate([{"role": "user", "content": "Return text: Hello, human!"}])
    assert resp.text == "Hello, human!"


@pytest.mark.asyncio
async def test_llm_mock_tool_call():
    llm = LLM(provider="mock")
    
    # Check tool directive
    resp = await llm.generate([{"role": "user", "content": 'Call tool: calculator {"a": 5, "b": 10}'}])
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0]["name"] == "calculator"
    assert resp.tool_calls[0]["arguments"] == {"a": 5, "b": 10}


@pytest.mark.asyncio
async def test_llm_mock_structured_json():
    llm = LLM(provider="mock")
    
    # Check JSON directive with response_format
    resp = await llm.generate(
        messages=[{"role": "user", "content": 'Return JSON: {"name": "Bob", "age": 30}'}],
        response_format=DummySchema
    )
    
    assert resp.parsed_output is not None
    assert resp.parsed_output.name == "Bob"
    assert resp.parsed_output.age == 30
