from typing import Dict, Any, Optional, Callable
from orchestrator.mcp import MCPTool, FunctionTool, tool as mcp_tool

class ToolRegistry:
    _registry: Dict[str, MCPTool] = {}
    _store: Optional[Any] = None

    @classmethod
    def set_store(cls, store: Any) -> None:
        """Sets the persistent database store."""
        cls._store = store

    @classmethod
    def register(cls, tool_instance: MCPTool) -> MCPTool:
        """Registers a tool instance in the registry."""
        cls._registry[tool_instance.name] = tool_instance
        if cls._store:
            cls._store.save_tool({
                "name": tool_instance.name,
                "description": tool_instance.description,
                "input_schema": tool_instance.input_schema,
                "output_schema": {},
                "permissions": [],
                "version": "1.0"
            })
        return tool_instance

    @classmethod
    def get(cls, name: str) -> Optional[MCPTool]:
        """Retrieves a registered tool by its name."""
        if cls._store:
            db_tool = cls._store.get_tool(name)
            if not db_tool:
                return None
            return cls._registry.get(db_tool["name"])
        return cls._registry.get(name)

    @classmethod
    def list_all(cls) -> Dict[str, MCPTool]:
        """Returns all registered tool names and instances."""
        if cls._store:
            db_tools = cls._store.list_tools()
            return {t["name"]: cls._registry[t["name"]] for t in db_tools if t["name"] in cls._registry}
        return cls._registry


def register_tool(name: Optional[str] = None, description: Optional[str] = None) -> Callable[[Callable], FunctionTool]:
    """Decorator to define a tool and automatically register it in the ToolRegistry."""
    def decorator(func: Callable) -> FunctionTool:
        # Wrap the function using the standard MCP tool decorator
        mcp_decorator = mcp_tool(name=name, description=description)
        tool_instance = mcp_decorator(func)
        ToolRegistry.register(tool_instance)
        return tool_instance
    return decorator
