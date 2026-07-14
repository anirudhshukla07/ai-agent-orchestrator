import os
import json
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from orchestrator.llm import LLM
from orchestrator.workflows.registry import WorkflowRegistry


class RoutingDecision(BaseModel):
    workflow_selected: str = Field(description="The name of the workflow selected to run the input.")
    confidence: float = Field(description="A confidence score from 0.0 to 1.0.")
    reason: str = Field(description="Explanation of why this workflow was selected.")


class WorkflowRouter:
    @staticmethod
    def get_llm_config() -> LLM:
        """Resolves the LLM configuration for the router from the environment."""
        provider = os.environ.get("LLM_PROVIDER", "mock")
        model = os.environ.get("LLM_MODEL", "mock-model")
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL")
        return LLM(
            provider=provider,
            model=model,
            api_key=api_key or "mock",
            base_url=base_url
        )

    @classmethod
    async def route(cls, inputs: Dict[str, Any]) -> RoutingDecision:
        """Determines the best workflow name to execute for the given inputs."""
        # Get list of registered workflows
        active_workflows = WorkflowRegistry.list_all()
        
        workflows_metadata = []
        for name in active_workflows:
            try:
                config = WorkflowRegistry._workflows.get(name)
                if not config and WorkflowRegistry._store:
                    config = WorkflowRegistry._store.get_workflow(name)
                
                if config:
                    workflows_metadata.append({
                        "name": config.get("name"),
                        "description": config.get("description") or f"Workflow to execute task graph {config.get('name')}",
                        "initial_input_keys": config.get("initial_input_keys", [])
                    })
            except Exception:
                pass

        if not active_workflows:
            return RoutingDecision(
                workflow_selected="rag_bot_workflow",
                confidence=1.0,
                reason="No workflows found in registry. Defaulting to rag_bot_workflow."
            )

        llm = cls.get_llm_config()

        # Handle Mock provider or direct rule-based bypass for standard testing
        if llm.provider == "mock":
            question = str(inputs.get("question", "")).lower()
            file_path = inputs.get("file_path")
            document_id = inputs.get("document_id")

            # Ingestion routing checks
            if file_path or document_id or any(kw in question for kw in ["ingest", "parse", "ocr", "embed"]):
                if "rag_ingestion_workflow" in active_workflows:
                    return RoutingDecision(
                        workflow_selected="rag_ingestion_workflow",
                        confidence=1.0,
                        reason="Mock routing: matched input schema or keywords for document ingestion."
                    )
            
            # Default fallback for mock
            if "rag_bot_workflow" in active_workflows:
                return RoutingDecision(
                    workflow_selected="rag_bot_workflow",
                    confidence=1.0,
                    reason="Mock routing: matched default RAG QA bot workflow."
                )
            
            # Absolute fallback
            return RoutingDecision(
                workflow_selected=active_workflows[0],
                confidence=0.5,
                reason=f"Mock routing: defaulting to first active workflow '{active_workflows[0]}'."
            )

        # Real LLM call
        system_prompt = (
            "You are a workflow routing classifier. Analyze the user request inputs and decide "
            "which workflow from the registry is the best candidate to process the request.\n\n"
            f"Registered workflows details:\n{json.dumps(workflows_metadata, indent=2)}\n\n"
            "Return a JSON response matching the RoutingDecision schema."
        )

        user_content = f"Inputs to route:\n{json.dumps(inputs, indent=2)}"
        
        try:
            response = await llm.generate(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                response_format=RoutingDecision
            )

            if response.parsed_output and isinstance(response.parsed_output, RoutingDecision):
                decision = response.parsed_output
                # Ensure the selected workflow is actually registered
                if decision.workflow_selected in active_workflows:
                    return decision
                
            # If text output was returned as JSON but not parsed_output
            if response.text:
                try:
                    data = json.loads(response.text)
                    decision = RoutingDecision(**data)
                    if decision.workflow_selected in active_workflows:
                        return decision
                except Exception:
                    pass

        except Exception as e:
            # Fallback to logs if LLM generation crashes
            pass

        # Fallback logic
        fallback_workflow = "rag_bot_workflow" if "rag_bot_workflow" in active_workflows else active_workflows[0]
        return RoutingDecision(
            workflow_selected=fallback_workflow,
            confidence=0.5,
            reason="Failed to resolve structured LLM router decision. Defaulting to fallback workflow."
        )
