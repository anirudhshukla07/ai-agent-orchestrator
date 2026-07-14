from abc import ABC, abstractmethod
import inspect
from typing import Any, Callable, Dict, Optional, Type, get_type_hints
from pydantic import BaseModel, Field, create_model, ConfigDict, PrivateAttr


class MCPTool(BaseModel, ABC):
    name: str
    description: str
    input_schema: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @abstractmethod
    async def execute(self, arguments: Dict[str, Any]) -> Any:
        """Executes the tool with the validated arguments."""
        pass

    def validate_arguments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Validates arguments against the input_schema.
        
        Subclasses can override this to implement precise validation.
        """
        # Base implementation: can be overridden by specific tool types
        return arguments


class FunctionTool(MCPTool):
    # Store the reference to the underlying function and validation model
    # Private attributes to prevent serialization/Pydantic issues
    _func: Callable = PrivateAttr()
    _validation_model: Type[BaseModel] = PrivateAttr()

    def __init__(self, name: str, description: str, input_schema: Dict[str, Any], func: Callable, validation_model: Type[BaseModel]):
        super().__init__(name=name, description=description, input_schema=input_schema)
        self._func = func
        self._validation_model = validation_model

    def validate_arguments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Validates the input parameters using the dynamically generated Pydantic model."""
        # Convert arguments into the validated Pydantic model and return as a dict
        validated = self._validation_model(**arguments)
        return validated.model_dump()

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        """Runs validation and calls the wrapped Python function (async or sync)."""
        validated_args = self.validate_arguments(arguments)
        if inspect.iscoroutinefunction(self._func):
            return await self._func(**validated_args)
        return self._func(**validated_args)


def tool(name: Optional[str] = None, description: Optional[str] = None) -> Callable[[Callable], FunctionTool]:
    """Decorator to convert a Python function into an MCPTool.
    
    Example:
        @tool(description="Adds two integers")
        async def add(a: int, b: int) -> int:
            return a + b
    """
    def decorator(func: Callable) -> FunctionTool:
        tool_name = name or func.__name__
        
        # Get signature and type hints
        sig = inspect.signature(func)
        type_hints = get_type_hints(func)
        
        # Construct fields for create_model
        fields = {}
        for param_name, param in sig.parameters.items():
            if param_name == "self" or param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            
            # Determine parameter type (default to Any)
            param_type = type_hints.get(param_name, Any)
            
            # Determine default value
            if param.default is inspect.Parameter.empty:
                fields[param_name] = (param_type, ...)
            else:
                fields[param_name] = (param_type, param.default)
                
        # Generate validation model
        model_name = f"{tool_name.title().replace('_', '')}Arguments"
        validation_model = create_model(model_name, **fields)
        
        # Extract docstring if description not provided
        tool_desc = description or ""
        if not tool_desc and func.__doc__:
            doc_lines = [line.strip() for line in func.__doc__.splitlines() if line.strip()]
            if doc_lines:
                tool_desc = doc_lines[0]
        if not tool_desc:
            tool_desc = f"Execute function {tool_name}"
            
        # Extract JSON Schema
        input_schema = validation_model.model_json_schema()
        
        # Remove metadata-only fields from schema to keep it clean for LLMs
        if "title" in input_schema:
            del input_schema["title"]
            
        return FunctionTool(
            name=tool_name,
            description=tool_desc,
            input_schema=input_schema,
            func=func,
            validation_model=validation_model
        )
        
    return decorator
