import asyncio
import os
import uuid
import json
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from orchestrator.graph import TaskGraph
from orchestrator.artefact import ArtefactManager
from orchestrator.ledger import Ledger, LedgerEvent
from orchestrator.store import SQLAlchemyLedgerStore, DBWorkflowRun
from orchestrator.llm import ModelRegistry

# Import registries and trigger auto-discovery of tools & workflows
from orchestrator.tools.registry import ToolRegistry
from orchestrator.workflows.registry import WorkflowRegistry
from orchestrator.workflows.router import WorkflowRouter
import orchestrator.tools
import orchestrator.workflows


app = FastAPI(
    title="Orchestration Platform Gateway",
    description="REST API & Dashboard for executing and monitoring agent task graph workflows."
)

# Initialize database store
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///orchestrator_ledger.db")
store = SQLAlchemyLedgerStore(database_url=DATABASE_URL)

# Configure registries to use database store
WorkflowRegistry.set_store(store)
ToolRegistry.set_store(store)
ModelRegistry.set_store(store)

# Sync default in-memory registries to database on startup
for wf_name, wf_config in WorkflowRegistry._workflows.items():
    store.save_workflow(wf_config)

for tool_name, tool_inst in ToolRegistry._registry.items():
    if not store.get_tool(tool_name):
        store.save_tool({
            "name": tool_inst.name,
            "description": tool_inst.description,
            "input_schema": tool_inst.input_schema,
            "output_schema": {},
            "permissions": [],
            "version": "1.0"
        })

# Memory store for active streaming queues
# Format: {run_id: asyncio.Queue}
run_queues: Dict[str, asyncio.Queue] = {}


class QuestionRequest(BaseModel):
    question: str
    session_id: Optional[str] = None


class IngestRequest(BaseModel):
    file_path: str
    document_id: str
    session_id: Optional[str] = None


class GenericRunRequest(BaseModel):
    inputs: Dict[str, Any]
    session_id: Optional[str] = None


async def execute_generic_workflow(run_id: str, workflow_name: str, inputs: Dict[str, Any], session_id: Optional[str] = None):
    """Executes any registered TaskGraph workflow in the background."""
    art_manager = ArtefactManager(storage_dir="./workspace_artefacts")
    inputs["session_id"] = session_id
    
    try:
        graph = WorkflowRegistry.get(workflow_name)
    except Exception as e:
        empty_ledger = Ledger(state=inputs)
        failed_ledger = empty_ledger.append(
            event_type="error",
            node_id="system",
            payload={"error": f"Failed to resolve workflow config: {e}"}
        )
        store.save_ledger(run_id, workflow_name, failed_ledger, session_id=session_id)
        queue = run_queues.get(run_id)
        if queue:
            await queue.put(failed_ledger.events[-1])
            await queue.put(None)
        return

    queue = run_queues.get(run_id)
    last_sent_index = -1

    async def on_ledger_update(ledger: Ledger):
        nonlocal last_sent_index
        store.save_ledger(run_id, workflow_name, ledger, session_id=session_id)
        if queue:
            for i in range(last_sent_index + 1, len(ledger.events)):
                await queue.put(ledger.events[i])
                last_sent_index = i

    try:
        # Save initial running state
        empty_ledger = Ledger(state=inputs)
        store.save_ledger(run_id, workflow_name, empty_ledger, session_id=session_id)

        # Execute DAG using auto-discovered tools
        await graph.execute(
            initial_state=inputs,
            artefact_manager=art_manager,
            global_tools=None,  # auto-resolves from ToolRegistry
            on_ledger_update=on_ledger_update
        )
    except Exception as e:
        current_ledger = store.get_ledger(run_id) or Ledger()
        failed_ledger = current_ledger.append(
            event_type="error",
            node_id="system",
            payload={"error": f"Workflow execution crash: {e}"}
        )
        store.save_ledger(run_id, workflow_name, failed_ledger, session_id=session_id)
        if queue:
            await queue.put(failed_ledger.events[-1])
    finally:
        if queue:
            await queue.put(None)
        if run_id in run_queues:
            del run_queues[run_id]


@app.post("/api/workflows/run/{workflow_name}")
async def run_generic_workflow(workflow_name: str, request: GenericRunRequest, background_tasks: BackgroundTasks):
    """Generic endpoint to trigger any registered workflow in the background."""
    if workflow_name not in WorkflowRegistry.list_all():
        raise HTTPException(status_code=404, detail=f"Workflow '{workflow_name}' not found.")
        
    run_id = str(uuid.uuid4())
    run_queues[run_id] = asyncio.Queue()
    
    background_tasks.add_task(execute_generic_workflow, run_id, workflow_name, request.inputs, request.session_id)
    
    return {"run_id": run_id, "message": f"Workflow '{workflow_name}' started successfully."}


# =====================================================================
# Workflow Routing and Backward Compatibility Endpoint Aliases
# =====================================================================

@app.post("/api/workflows/route")
async def route_workflow_endpoint(request: GenericRunRequest, background_tasks: BackgroundTasks):
    """Dynamically routes inputs to the best workflow using LLM intent classification and executes it."""
    decision = await WorkflowRouter.route(request.inputs)
    workflow_name = decision.workflow_selected

    run_id = str(uuid.uuid4())
    run_queues[run_id] = asyncio.Queue()

    background_tasks.add_task(
        execute_generic_workflow,
        run_id,
        workflow_name,
        request.inputs,
        request.session_id
    )

    return {
        "run_id": run_id,
        "workflow_selected": workflow_name,
        "confidence": decision.confidence,
        "reason": decision.reason,
        "message": f"Workflow '{workflow_name}' dynamically selected and started successfully."
    }


@app.post("/api/workflows/run")
async def run_workflow(request: QuestionRequest, background_tasks: BackgroundTasks):
    """Submits a query to trigger the dynamically routed workflow in the background (Alias)."""
    inputs = {"question": request.question}
    decision = await WorkflowRouter.route(inputs)
    workflow_name = decision.workflow_selected

    run_id = str(uuid.uuid4())
    run_queues[run_id] = asyncio.Queue()
    
    background_tasks.add_task(
        execute_generic_workflow, 
        run_id, 
        workflow_name, 
        inputs,
        request.session_id
    )
    
    return {
        "run_id": run_id,
        "workflow_selected": workflow_name,
        "message": f"Workflow '{workflow_name}' started successfully."
    }



@app.post("/api/workflows/ingest")
async def run_ingestion(request: IngestRequest, background_tasks: BackgroundTasks):
    """Submits a document details to trigger the RAG document ingestion workflow in the background (Alias)."""
    run_id = str(uuid.uuid4())
    run_queues[run_id] = asyncio.Queue()
    
    background_tasks.add_task(
        execute_generic_workflow, 
        run_id, 
        "rag_ingestion_workflow", 
        {"file_path": request.file_path, "document_id": request.document_id},
        request.session_id
    )
    
    return {"run_id": run_id, "message": "Ingestion started successfully."}


@app.get("/api/workflows/runs")
def list_workflow_runs():
    """Lists all historical workflow execution runs and their status."""
    return store.list_runs()


@app.get("/api/workflows/runs/{run_id}")
def get_workflow_run(run_id: str):
    """Returns the full ledger audit log, final outputs, and Phase 4 structured properties of a specific run."""
    ledger = store.get_ledger(run_id)
    if not ledger:
        raise HTTPException(status_code=404, detail="Workflow run not found.")
    
    # Fetch the DB record directly to extract Phase 4 columns
    db_run = None
    with store.Session() as session:
        db_run = session.query(DBWorkflowRun).filter(DBWorkflowRun.id == run_id).first()
        if db_run:
            session_id = db_run.session_id
            user_input = db_run.user_input
            workflow_selected = db_run.workflow_selected
            steps_executed = json.loads(db_run.steps_executed or "[]")
            tool_outputs = json.loads(db_run.tool_outputs or "{}")
            retrieved_documents = json.loads(db_run.retrieved_documents or "[]")
            model_outputs = json.loads(db_run.model_outputs or "[]")
            final_response = db_run.final_response
            citations = json.loads(db_run.citations or "[]")
            errors = json.loads(db_run.errors or "[]")
            latency = db_run.latency
            cost = db_run.cost
        else:
            session_id = None
            user_input = None
            workflow_selected = None
            steps_executed = []
            tool_outputs = {}
            retrieved_documents = []
            model_outputs = []
            final_response = None
            citations = []
            errors = []
            latency = 0.0
            cost = 0.0

    # Calculate status generically
    error_events = [e for e in ledger.events if e.event_type == "error"]
    status = "RUNNING" if run_id in run_queues else ("FAILED" if error_events else "COMPLETED")
    
    return {
        "run_id": run_id,
        "name": db_run.name if db_run else "unknown",
        "status": status,
        "state": ledger.state,
        "events": [e.model_dump() for e in ledger.events],
        
        # Phase 4 Structured Outputs
        "session_id": session_id,
        "user_input": user_input,
        "workflow_selected": workflow_selected,
        "steps_executed": steps_executed,
        "tool_outputs": tool_outputs,
        "retrieved_documents": retrieved_documents,
        "model_outputs": model_outputs,
        "final_response": final_response,
        "citations": citations,
        "errors": errors,
        "latency": latency,
        "cost": cost
    }


@app.get("/api/workflows/runs/{run_id}/stream")
async def stream_workflow_run(run_id: str):
    """Streams ledger events in real-time as Server-Sent Events (SSE)."""
    if run_id not in run_queues:
        # If run finished, re-fetch existing events from DB and return immediately
        ledger = store.get_ledger(run_id)
        if not ledger:
            raise HTTPException(status_code=404, detail="Workflow run queue not found.")
            
        async def static_event_generator():
            for e in ledger.events:
                e_data = e.model_dump()
                e_data["timestamp"] = e.timestamp.isoformat()
                yield f"data: {json.dumps(e_data)}\n\n"
            yield "data: [DONE]\n\n"
            
        return StreamingResponse(static_event_generator(), media_type="text/event-stream")

    queue = run_queues[run_id]

    async def event_generator():
        try:
            while True:
                event: LedgerEvent = await queue.get()
                if event is None:
                    break
                e_data = event.model_dump()
                e_data["timestamp"] = event.timestamp.isoformat()
                yield f"data: {json.dumps(e_data)}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            if run_id in run_queues:
                del run_queues[run_id]
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/dashboard", response_class=HTMLResponse)
def serve_dashboard():
    """Serves the interactive graph dashboard HTML page."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    tmpl_path = os.path.join(base_dir, "templates", "dashboard.html")
    
    if not os.path.exists(tmpl_path):
        raise HTTPException(status_code=404, detail="Dashboard template not found.")
        
    with open(tmpl_path, "r", encoding="utf-8") as f:
        html_content = f.read()
        
    return HTMLResponse(content=html_content)


async def resume_generic_workflow(run_id: str, resume_ledger: Ledger):
    """Resumes a failed workflow run in the background."""
    art_manager = ArtefactManager(storage_dir="./workspace_artefacts")
    
    # Get workflow name from the run record
    db_run = None
    with store.Session() as session:
        db_run = session.query(DBWorkflowRun).filter(DBWorkflowRun.id == run_id).first()
    if not db_run:
        return
    workflow_name = db_run.name
    
    try:
        graph = WorkflowRegistry.get(workflow_name)
    except Exception as e:
        queue = run_queues.get(run_id)
        if queue:
            await queue.put(None)
        return
    
    queue = run_queues.get(run_id)
    last_sent_index = len(resume_ledger.events) - 1

    async def on_ledger_update(ledger: Ledger):
        nonlocal last_sent_index
        store.save_ledger(run_id, workflow_name, ledger)
        if queue:
            for i in range(last_sent_index + 1, len(ledger.events)):
                await queue.put(ledger.events[i])
                last_sent_index = i

    try:
        await graph.execute(
            initial_state=resume_ledger.state,
            artefact_manager=art_manager,
            global_tools=None,
            on_ledger_update=on_ledger_update,
            resume_ledger=resume_ledger
        )
    except Exception as e:
        current_ledger = store.get_ledger(run_id) or Ledger()
        failed_ledger = current_ledger.append(
            event_type="error",
            node_id="system",
            payload={"error": f"Workflow execution crash on resume: {e}"}
        )
        store.save_ledger(run_id, workflow_name, failed_ledger)
        if queue:
            await queue.put(failed_ledger.events[-1])
    finally:
        if queue:
            await queue.put(None)
        if run_id in run_queues:
            del run_queues[run_id]


@app.post("/api/workflows/resume/{run_id}")
async def resume_workflow_endpoint(run_id: str, background_tasks: BackgroundTasks):
    """Resumes a failed workflow run from where it stopped."""
    ledger = store.get_ledger(run_id)
    if not ledger:
        raise HTTPException(status_code=404, detail="Workflow run not found.")
    
    # Verify last event was indeed an error
    error_events = [e for e in ledger.events if e.event_type == "error"]
    if not error_events:
        raise HTTPException(status_code=400, detail="Cannot resume a workflow run that did not fail.")
    
    # Check if currently running
    if run_id in run_queues:
        raise HTTPException(status_code=400, detail="Workflow run is already executing.")
        
    run_queues[run_id] = asyncio.Queue()
    
    background_tasks.add_task(resume_generic_workflow, run_id, ledger)
    
    return {"run_id": run_id, "message": "Workflow run resumed successfully."}


@app.get("/api/registry/workflows")
def list_registry_workflows():
    """Lists all registered workflows in the database."""
    return store.list_workflows()


@app.post("/api/registry/workflows")
def create_registry_workflow(config: Dict[str, Any]):
    """Registers a new workflow config in the database."""
    if "name" not in config:
        raise HTTPException(status_code=400, detail="Workflow configuration must have a 'name' field.")
    store.save_workflow(config)
    # Also register in WorkflowRegistry in-memory to enable compiling on get
    WorkflowRegistry.register(config)
    return {"message": f"Workflow '{config['name']}' registered successfully."}


@app.get("/api/registry/tools")
def list_registry_tools():
    """Lists all registered tools."""
    return store.list_tools()


@app.get("/api/registry/models")
def list_registry_models():
    """Lists all registered models."""
    return store.list_models()


@app.get("/api/observability/metrics")
def get_observability_metrics():
    """Returns aggregated execution, cost, latency, and error statistics."""
    return store.get_observability_metrics()

