import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import (
    create_engine, Column, Integer, String, Text, DateTime, ForeignKey, Index, Float
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from orchestrator.ledger import Ledger, LedgerEvent, EventType

Base = declarative_base()


class DBWorkflowRun(Base):
    __tablename__ = "workflow_runs"

    id = Column(String(50), primary_key=True)
    name = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    state = Column(Text, default="{}")
    checkpoints = Column(Text, default="{}")

    # Phase 4 Structured Columns
    session_id = Column(String(50), nullable=True)
    user_input = Column(Text, nullable=True)
    workflow_selected = Column(String(100), nullable=True)
    steps_executed = Column(Text, default="[]")
    tool_outputs = Column(Text, default="{}")
    retrieved_documents = Column(Text, default="[]")
    model_outputs = Column(Text, default="[]")
    final_response = Column(Text, nullable=True)
    citations = Column(Text, default="[]")
    errors = Column(Text, default="[]")
    latency = Column(Float, default=0.0)
    cost = Column(Float, default=0.0)

    events = relationship("DBLedgerEvent", back_populates="run", cascade="all, delete-orphan", order_by="DBLedgerEvent.index")


class DBLedgerEvent(Base):
    __tablename__ = "ledger_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(50), ForeignKey("workflow_runs.id", ondelete="CASCADE"), nullable=False)
    index = Column(Integer, nullable=False)
    timestamp = Column(DateTime, nullable=False)
    node_id = Column(String(100), nullable=False)
    event_type = Column(String(50), nullable=False)
    payload = Column(Text, default="{}")
    previous_hash = Column(String(64), nullable=True)
    event_hash = Column(String(64), nullable=True)

    run = relationship("DBWorkflowRun", back_populates="events")

    __table_args__ = (
        Index("idx_run_id_event_index", "run_id", "index", unique=True),
    )


class DBRegisteredWorkflow(Base):
    __tablename__ = "registered_workflows"

    workflow_id = Column(String(50), primary_key=True)
    name = Column(String(100), nullable=False, unique=True)
    description = Column(Text, nullable=True)
    initial_input_keys = Column(Text, default="[]")
    input_schema = Column(Text, default="{}")
    output_schema = Column(Text, default="{}")
    workflow_steps = Column(Text, nullable=False)
    tools_used = Column(Text, default="[]")
    model_policy = Column(Text, nullable=True)
    permissions = Column(Text, default="[]")
    version = Column(String(20), default="1.0")
    status = Column(String(20), default="active")


class DBRegisteredTool(Base):
    __tablename__ = "registered_tools"

    tool_id = Column(String(50), primary_key=True)
    name = Column(String(100), nullable=False, unique=True)
    description = Column(Text, nullable=True)
    input_schema = Column(Text, default="{}")
    output_schema = Column(Text, default="{}")
    permissions = Column(Text, default="[]")
    version = Column(String(20), default="1.0")


class DBRegisteredModel(Base):
    __tablename__ = "registered_models"

    model_id = Column(String(50), primary_key=True)
    provider = Column(String(50), nullable=False)
    version = Column(String(20), default="1.0")
    capabilities = Column(Text, default="[]")
    context_window = Column(Integer, default=4096)
    cost = Column(Text, default="{}")
    latency = Column(Float, default=0.0)


class SQLAlchemyLedgerStore:
    def __init__(self, database_url: str = ""
    ""):
        self.engine = create_engine(database_url, connect_args={"check_same_thread": False} if database_url.startswith("sqlite") else {})
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def save_ledger(self, run_id: str, workflow_name: str, ledger: Ledger, session_id: Optional[str] = None) -> None:
        """Saves or updates a workflow run and appends new events to the persistent SQL database."""
        # Extract structured Phase 4 properties from ledger
        user_input = ledger.state.get("question") or ledger.state.get("file_path")
        if not user_input and len(ledger.events) > 0:
            first_event = ledger.events[0]
            if first_event.event_type == EventType.NODE_STARTED:
                inputs = first_event.payload.get("inputs", {})
                user_input = inputs.get("question") or inputs.get("file_path") or next(iter(inputs.values()), None) if inputs else None
        if user_input is not None:
            user_input = str(user_input)

        workflow_selected = workflow_name

        steps_set = set()
        tool_outputs_dict = {}
        retrieved_docs_list = []
        model_outputs_list = []
        errors_list = []

        for event in ledger.events:
            if event.event_type in (EventType.NODE_COMPLETED, EventType.NODE_SKIPPED):
                steps_set.add(event.node_id)
                if event.event_type == EventType.NODE_COMPLETED:
                    local_outputs = event.payload.get("local_outputs")
                    if local_outputs:
                        tool_outputs_dict[event.node_id] = local_outputs
                        if "chunks" in local_outputs:
                            chunks = local_outputs["chunks"]
                            if isinstance(chunks, list):
                                for chunk in chunks:
                                    if isinstance(chunk, dict) and "source" in chunk:
                                        retrieved_docs_list.append(chunk)
            
            if event.event_type == EventType.TOOL_RESPONSE:
                tool_name = event.payload.get("tool_name", "unknown")
                result = event.payload.get("result")
                tool_outputs_dict[f"{event.node_id}.{tool_name}"] = result
                
                if tool_name == "hybrid_db_search" and isinstance(result, dict) and "chunks" in result:
                    for chunk in result["chunks"]:
                        if isinstance(chunk, dict) and "source" in chunk:
                            retrieved_docs_list.append(chunk)

            if event.event_type == EventType.THOUGHT:
                thought = event.payload.get("thought")
                if thought:
                    model_outputs_list.append(thought)
            
            if event.event_type == EventType.ERROR:
                err = event.payload.get("error")
                if err:
                    errors_list.append(err)

        steps_executed = list(steps_set)

        final_response = ledger.state.get("grounded_answer") or ledger.state.get("raw_answer") or ledger.state.get("output")
        if not final_response and len(ledger.events) > 0:
            for event in reversed(ledger.events):
                if event.event_type == EventType.NODE_COMPLETED:
                    outputs = event.payload.get("outputs", {})
                    final_response = outputs.get("grounded_answer") or outputs.get("raw_answer") or outputs.get("output") or next(iter(outputs.values()), None) if outputs else None
                    if final_response:
                        break
        if final_response is not None:
            final_response = str(final_response)

        citations_set = set()
        if final_response:
            found = re.findall(r"\[([^\]]+\.(?:pdf|txt|docx?))\]", final_response)
            citations_set.update(found)
            found_janes = re.findall(r"\[(Janes[^\]]+)\]", final_response)
            citations_set.update(found_janes)

        citations = list(citations_set)

        latency = 0.0
        if len(ledger.events) > 1:
            try:
                dt = ledger.events[-1].timestamp - ledger.events[0].timestamp
                latency = dt.total_seconds()
            except Exception:
                pass

        cost = len(model_outputs_list) * 0.0015

        with self.Session() as session:
            # 1. Update or create the workflow run record
            db_run = session.query(DBWorkflowRun).filter(DBWorkflowRun.id == run_id).first()
            if not db_run:
                db_run = DBWorkflowRun(
                    id=run_id,
                    name=workflow_name,
                    state=json.dumps(ledger.state),
                    checkpoints=json.dumps({str(k): v for k, v in ledger.checkpoints.items()}),
                    session_id=session_id,
                    user_input=user_input,
                    workflow_selected=workflow_selected,
                    steps_executed=json.dumps(steps_executed),
                    tool_outputs=json.dumps(tool_outputs_dict),
                    retrieved_documents=json.dumps(retrieved_docs_list),
                    model_outputs=json.dumps(model_outputs_list),
                    final_response=final_response,
                    citations=json.dumps(citations),
                    errors=json.dumps(errors_list),
                    latency=latency,
                    cost=cost
                )
                session.add(db_run)
            else:
                db_run.state = json.dumps(ledger.state)
                db_run.checkpoints = json.dumps({str(k): v for k, v in ledger.checkpoints.items()})
                if session_id is not None:
                    db_run.session_id = session_id
                db_run.user_input = user_input
                db_run.workflow_selected = workflow_selected
                db_run.steps_executed = json.dumps(steps_executed)
                db_run.tool_outputs = json.dumps(tool_outputs_dict)
                db_run.retrieved_documents = json.dumps(retrieved_docs_list)
                db_run.model_outputs = json.dumps(model_outputs_list)
                db_run.final_response = final_response
                db_run.citations = json.dumps(citations)
                db_run.errors = json.dumps(errors_list)
                db_run.latency = latency
                db_run.cost = cost

            # 2. Query existing events count to avoid duplicates (append-only)
            existing_event_count = session.query(DBLedgerEvent).filter(DBLedgerEvent.run_id == run_id).count()

            # 3. Save new events
            for i in range(existing_event_count, len(ledger.events)):
                event = ledger.events[i]
                
                # Convert timezone-aware datetime to naive UTC for SQLite storage compatibility
                naive_ts = event.timestamp
                if naive_ts.tzinfo is not None:
                    naive_ts = naive_ts.astimezone(timezone.utc).replace(tzinfo=None)

                db_event = DBLedgerEvent(
                    run_id=run_id,
                    index=event.index,
                    timestamp=naive_ts,
                    node_id=event.node_id,
                    event_type=event.event_type.value,
                    payload=json.dumps(event.payload),
                    previous_hash=event.previous_hash,
                    event_hash=event.event_hash
                )
                session.add(db_event)

            session.commit()

    def get_ledger(self, run_id: str) -> Optional[Ledger]:
        """Loads and reconstructs a full Ledger instance from the database."""
        with self.Session() as session:
            db_run = session.query(DBWorkflowRun).filter(DBWorkflowRun.id == run_id).first()
            if not db_run:
                return None

            # Reconstruct checkpoints
            try:
                raw_checkpoints = json.loads(db_run.checkpoints)
                checkpoints = {int(k): v for k, v in raw_checkpoints.items()}
            except Exception:
                checkpoints = {}

            # Reconstruct events list
            events = []
            for db_event in db_run.events:
                # Add timezone-aware UTC info to datetime
                utc_ts = db_event.timestamp.replace(tzinfo=timezone.utc)
                
                event = LedgerEvent(
                    index=db_event.index,
                    timestamp=utc_ts,
                    node_id=db_event.node_id,
                    event_type=EventType(db_event.event_type),
                    payload=json.loads(db_event.payload),
                    previous_hash=db_event.previous_hash,
                    event_hash=db_event.event_hash
                )
                events.append(event)

            state = json.loads(db_run.state)

            return Ledger(
                events=tuple(events),
                state=state,
                checkpoints=checkpoints
            )

    def list_runs(self) -> List[Dict[str, Any]]:
        """Returns a list of all historical workflow runs and their metadata."""
        with self.Session() as session:
            runs = session.query(DBWorkflowRun).order_by(DBWorkflowRun.created_at.desc()).all()
            result = []
            for r in runs:
                # Count errors if any
                error_count = session.query(DBLedgerEvent).filter(
                    DBLedgerEvent.run_id == r.id,
                    DBLedgerEvent.event_type == "error"
                ).count()
                
                # Check for completion event
                completed = session.query(DBLedgerEvent).filter(
                    DBLedgerEvent.run_id == r.id,
                    DBLedgerEvent.event_type == "node_completed"
                ).count() > 0

                status = "FAILED" if error_count > 0 else ("COMPLETED" if completed else "RUNNING")
                
                result.append({
                    "id": r.id,
                    "name": r.name,
                    "created_at": r.created_at.replace(tzinfo=timezone.utc).isoformat(),
                    "status": status,
                    "state": json.loads(r.state),
                    "session_id": r.session_id,
                    "user_input": r.user_input,
                    "workflow_selected": r.workflow_selected,
                    "steps_executed": json.loads(r.steps_executed or "[]"),
                    "tool_outputs": json.loads(r.tool_outputs or "{}"),
                    "retrieved_documents": json.loads(r.retrieved_documents or "[]"),
                    "model_outputs": json.loads(r.model_outputs or "[]"),
                    "final_response": r.final_response,
                    "citations": json.loads(r.citations or "[]"),
                    "errors": json.loads(r.errors or "[]"),
                    "latency": r.latency,
                    "cost": r.cost
                })
            return result

    # Workflow registry methods
    def save_workflow(self, w_dict: Dict[str, Any]) -> None:
        """Saves or updates a registered workflow config in the database."""
        w_id = w_dict.get("workflow_id") or f"wf_{w_dict['name']}"
        with self.Session() as session:
            db_wf = session.query(DBRegisteredWorkflow).filter(DBRegisteredWorkflow.workflow_id == w_id).first()
            if not db_wf:
                # Also check by name
                db_wf = session.query(DBRegisteredWorkflow).filter(DBRegisteredWorkflow.name == w_dict["name"]).first()
            
            steps = w_dict.get("nodes", w_dict.get("workflow_steps", []))
            
            if not db_wf:
                db_wf = DBRegisteredWorkflow(
                    workflow_id=w_id,
                    name=w_dict["name"],
                    description=w_dict.get("description"),
                    initial_input_keys=json.dumps(w_dict.get("initial_input_keys", [])),
                    input_schema=json.dumps(w_dict.get("input_schema", {})),
                    output_schema=json.dumps(w_dict.get("output_schema", {})),
                    workflow_steps=json.dumps(steps),
                    tools_used=json.dumps(w_dict.get("tools_used", [])),
                    model_policy=json.dumps(w_dict.get("model_policy", {})),
                    permissions=json.dumps(w_dict.get("permissions", [])),
                    version=w_dict.get("version", "1.0"),
                    status=w_dict.get("status", "active")
                )
                session.add(db_wf)
            else:
                db_wf.name = w_dict["name"]
                db_wf.description = w_dict.get("description", db_wf.description)
                db_wf.initial_input_keys = json.dumps(w_dict.get("initial_input_keys", json.loads(db_wf.initial_input_keys) if db_wf.initial_input_keys else []))
                db_wf.input_schema = json.dumps(w_dict.get("input_schema", json.loads(db_wf.input_schema)))
                db_wf.output_schema = json.dumps(w_dict.get("output_schema", json.loads(db_wf.output_schema)))
                db_wf.workflow_steps = json.dumps(steps)
                db_wf.tools_used = json.dumps(w_dict.get("tools_used", json.loads(db_wf.tools_used)))
                db_wf.model_policy = json.dumps(w_dict.get("model_policy", json.loads(db_wf.model_policy) if db_wf.model_policy else {}))
                db_wf.permissions = json.dumps(w_dict.get("permissions", json.loads(db_wf.permissions)))
                db_wf.version = w_dict.get("version", db_wf.version)
                db_wf.status = w_dict.get("status", db_wf.status)
            session.commit()

    def get_workflow(self, name_or_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a registered workflow configuration dictionary."""
        with self.Session() as session:
            db_wf = session.query(DBRegisteredWorkflow).filter(
                (DBRegisteredWorkflow.workflow_id == name_or_id) | (DBRegisteredWorkflow.name == name_or_id)
            ).first()
            if not db_wf:
                return None
            return {
                "workflow_id": db_wf.workflow_id,
                "name": db_wf.name,
                "description": db_wf.description,
                "initial_input_keys": json.loads(db_wf.initial_input_keys) if db_wf.initial_input_keys else [],
                "input_schema": json.loads(db_wf.input_schema),
                "output_schema": json.loads(db_wf.output_schema),
                "nodes": json.loads(db_wf.workflow_steps),
                "tools_used": json.loads(db_wf.tools_used),
                "model_policy": json.loads(db_wf.model_policy) if db_wf.model_policy else {},
                "permissions": json.loads(db_wf.permissions),
                "version": db_wf.version,
                "status": db_wf.status
            }

    def list_workflows(self) -> List[Dict[str, Any]]:
        """Lists all registered workflows."""
        with self.Session() as session:
            wfs = session.query(DBRegisteredWorkflow).all()
            return [
                {
                    "workflow_id": w.workflow_id,
                    "name": w.name,
                    "description": w.description,
                    "initial_input_keys": json.loads(w.initial_input_keys) if w.initial_input_keys else [],
                    "input_schema": json.loads(w.input_schema),
                    "output_schema": json.loads(w.output_schema),
                    "nodes": json.loads(w.workflow_steps),
                    "tools_used": json.loads(w.tools_used),
                    "model_policy": json.loads(w.model_policy) if w.model_policy else {},
                    "permissions": json.loads(w.permissions),
                    "version": w.version,
                    "status": w.status
                }
                for w in wfs
            ]

    # Tool registry methods
    def save_tool(self, tool_dict: Dict[str, Any]) -> None:
        """Saves or updates a registered tool in the database."""
        t_id = tool_dict.get("tool_id") or f"tool_{tool_dict['name']}"
        with self.Session() as session:
            db_tool = session.query(DBRegisteredTool).filter(DBRegisteredTool.tool_id == t_id).first()
            if not db_tool:
                db_tool = session.query(DBRegisteredTool).filter(DBRegisteredTool.name == tool_dict["name"]).first()
            
            if not db_tool:
                db_tool = DBRegisteredTool(
                    tool_id=t_id,
                    name=tool_dict["name"],
                    description=tool_dict.get("description"),
                    input_schema=json.dumps(tool_dict.get("input_schema", {})),
                    output_schema=json.dumps(tool_dict.get("output_schema", {})),
                    permissions=json.dumps(tool_dict.get("permissions", [])),
                    version=tool_dict.get("version", "1.0")
                )
                session.add(db_tool)
            else:
                db_tool.name = tool_dict["name"]
                db_tool.description = tool_dict.get("description", db_tool.description)
                db_tool.input_schema = json.dumps(tool_dict.get("input_schema", json.loads(db_tool.input_schema)))
                db_tool.output_schema = json.dumps(tool_dict.get("output_schema", json.loads(db_tool.output_schema)))
                db_tool.permissions = json.dumps(tool_dict.get("permissions", json.loads(db_tool.permissions)))
                db_tool.version = tool_dict.get("version", db_tool.version)
            session.commit()

    def get_tool(self, name_or_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a registered tool dictionary."""
        with self.Session() as session:
            db_tool = session.query(DBRegisteredTool).filter(
                (DBRegisteredTool.tool_id == name_or_id) | (DBRegisteredTool.name == name_or_id)
            ).first()
            if not db_tool:
                return None
            return {
                "tool_id": db_tool.tool_id,
                "name": db_tool.name,
                "description": db_tool.description,
                "input_schema": json.loads(db_tool.input_schema),
                "output_schema": json.loads(db_tool.output_schema),
                "permissions": json.loads(db_tool.permissions),
                "version": db_tool.version
            }

    def list_tools(self) -> List[Dict[str, Any]]:
        """Lists all registered tools."""
        with self.Session() as session:
            tools = session.query(DBRegisteredTool).all()
            return [
                {
                    "tool_id": t.tool_id,
                    "name": t.name,
                    "description": t.description,
                    "input_schema": json.loads(t.input_schema),
                    "output_schema": json.loads(t.output_schema),
                    "permissions": json.loads(t.permissions),
                    "version": t.version
                }
                for t in tools
            ]

    # Model registry methods
    def save_model(self, model_dict: Dict[str, Any]) -> None:
        """Saves or updates a registered model in the database."""
        m_id = model_dict["model_id"]
        with self.Session() as session:
            db_model = session.query(DBRegisteredModel).filter(DBRegisteredModel.model_id == m_id).first()
            if not db_model:
                db_model = DBRegisteredModel(
                    model_id=m_id,
                    provider=model_dict["provider"],
                    version=model_dict.get("version", "1.0"),
                    capabilities=json.dumps(model_dict.get("capabilities", [])),
                    context_window=model_dict.get("context_window", 4096),
                    cost=json.dumps(model_dict.get("cost", {})),
                    latency=model_dict.get("latency", 0.0)
                )
                session.add(db_model)
            else:
                db_model.provider = model_dict["provider"]
                db_model.version = model_dict.get("version", db_model.version)
                db_model.capabilities = json.dumps(model_dict.get("capabilities", json.loads(db_model.capabilities)))
                db_model.context_window = model_dict.get("context_window", db_model.context_window)
                db_model.cost = json.dumps(model_dict.get("cost", json.loads(db_model.cost)))
                db_model.latency = model_dict.get("latency", db_model.latency)
            session.commit()

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a registered model details."""
        with self.Session() as session:
            db_model = session.query(DBRegisteredModel).filter(DBRegisteredModel.model_id == model_id).first()
            if not db_model:
                return None
            return {
                "model_id": db_model.model_id,
                "provider": db_model.provider,
                "version": db_model.version,
                "capabilities": json.loads(db_model.capabilities),
                "context_window": db_model.context_window,
                "cost": json.loads(db_model.cost),
                "latency": db_model.latency
            }

    def list_models(self) -> List[Dict[str, Any]]:
        """Lists all registered models."""
        with self.Session() as session:
            models = session.query(DBRegisteredModel).all()
            return [
                {
                    "model_id": m.model_id,
                    "provider": m.provider,
                    "version": m.version,
                    "capabilities": json.loads(m.capabilities),
                    "context_window": m.context_window,
                    "cost": json.loads(m.cost),
                    "latency": m.latency
                }
                for m in models
            ]

    def get_observability_metrics(self) -> Dict[str, Any]:
        """Calculates and returns aggregated observability analytics from all historical runs."""
        with self.Session() as session:
            runs = session.query(DBWorkflowRun).all()
            
            total_runs = len(runs)
            if total_runs == 0:
                return {
                    "total_runs": 0,
                    "success_count": 0,
                    "failure_count": 0,
                    "running_count": 0,
                    "success_rate": 0.0,
                    "failure_rate": 0.0,
                    "total_cost": 0.0,
                    "average_latency": 0.0,
                    "workflows": {},
                    "errors": []
                }
            
            success_count = 0
            failure_count = 0
            running_count = 0
            total_cost = 0.0
            total_latency = 0.0
            
            workflows_stats = {}
            error_frequencies = {}

            for r in runs:
                # Count errors if any
                error_list = json.loads(r.errors or "[]")
                error_count = len(error_list)
                
                # Check for completion event
                completed = session.query(DBLedgerEvent).filter(
                    DBLedgerEvent.run_id == r.id,
                    DBLedgerEvent.event_type == "node_completed"
                ).count() > 0

                status = "FAILED" if error_count > 0 else ("COMPLETED" if completed else "RUNNING")
                
                if status == "COMPLETED":
                    success_count += 1
                elif status == "FAILED":
                    failure_count += 1
                else:
                    running_count += 1
                    
                total_cost += r.cost or 0.0
                total_latency += r.latency or 0.0
                
                # Group by workflow name
                wf = r.name
                if wf not in workflows_stats:
                    workflows_stats[wf] = {
                        "total_runs": 0,
                        "success_runs": 0,
                        "failed_runs": 0,
                        "total_cost": 0.0,
                        "total_latency": 0.0
                    }
                
                workflows_stats[wf]["total_runs"] += 1
                if status == "COMPLETED":
                    workflows_stats[wf]["success_runs"] += 1
                elif status == "FAILED":
                    workflows_stats[wf]["failed_runs"] += 1
                workflows_stats[wf]["total_cost"] += r.cost or 0.0
                workflows_stats[wf]["total_latency"] += r.latency or 0.0
                
                # Collect errors frequency
                for err in error_list:
                    error_frequencies[err] = error_frequencies.get(err, 0) + 1
                    
            # Compute averages/rates
            success_rate = (success_count / total_runs) * 100
            failure_rate = (failure_count / total_runs) * 100
            average_latency = total_latency / total_runs
            
            # Format workflows stats
            formatted_workflows = {}
            for wf, stats in workflows_stats.items():
                w_total = stats["total_runs"]
                formatted_workflows[wf] = {
                    "total_runs": w_total,
                    "success_rate": (stats["success_runs"] / w_total) * 100 if w_total > 0 else 0.0,
                    "failure_rate": (stats["failed_runs"] / w_total) * 100 if w_total > 0 else 0.0,
                    "average_cost": stats["total_cost"] / w_total if w_total > 0 else 0.0,
                    "total_cost": stats["total_cost"],
                    "average_latency": stats["total_latency"] / w_total if w_total > 0 else 0.0
                }
                
            # Format error frequencies
            sorted_errors = sorted(error_frequencies.items(), key=lambda x: x[1], reverse=True)
            formatted_errors = [{"error": err, "count": count} for err, count in sorted_errors]
            
            return {
                "total_runs": total_runs,
                "success_count": success_count,
                "failure_count": failure_count,
                "running_count": running_count,
                "success_rate": round(success_rate, 2),
                "failure_rate": round(failure_rate, 2),
                "total_cost": round(total_cost, 4),
                "average_latency": round(average_latency, 4),
                "workflows": formatted_workflows,
                "errors": formatted_errors
            }

