from typing import Dict, Any, List, Optional
from orchestrator.graph import TaskGraph

class WorkflowRegistry:
    _workflows: Dict[str, Dict[str, Any]] = {}
    _store: Optional[Any] = None

    @classmethod
    def set_store(cls, store: Any) -> None:
        """Sets the persistent database store."""
        cls._store = store

    @classmethod
    def register(cls, config: Dict[str, Any]) -> None:
        """Registers a workflow configuration dictionary."""
        name = config.get("name")
        if not name:
            raise ValueError("Workflow configuration must have a 'name' field.")
        cls._workflows[name] = config
        if cls._store:
            cls._store.save_workflow(config)

    @classmethod
    def get(cls, name: str) -> TaskGraph:
        """Retrieves and compiles the TaskGraph configuration on demand."""
        config = None
        if cls._store:
            config = cls._store.get_workflow(name)
        if not config:
            config = cls._workflows.get(name)
        if not config:
            raise KeyError(f"Workflow '{name}' is not registered.")
        return TaskGraph.from_config(config)

    @classmethod
    def list_all(cls) -> List[str]:
        """Returns a list of all registered workflow names."""
        names = set(cls._workflows.keys())
        if cls._store:
            for w in cls._store.list_workflows():
                names.add(w["name"])
        return list(names)

