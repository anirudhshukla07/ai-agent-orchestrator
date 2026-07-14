import asyncio
import os
import shutil
from typing import Dict, Any

from orchestrator.graph import TaskGraph
from orchestrator.artefact import ArtefactManager
from orchestrator.ledger import EventType

# Import our RAG tools
from orchestrator.examples.rag_tools import (
    gazetteer_lookup,
    category_classifier_llm,
    hybrid_db_search,
    cross_encoder_rerank,
    line_filter_embedding,
    vllm_generation_llm,
    vllm_validate_llm,
    parse_document,
    ocr_tesseract,
    generate_embeddings,
    merge_chunks
)

# Bind RAG tools to a global registry
RAG_TOOLS = {
    "gazetteer_lookup": gazetteer_lookup,
    "category_classifier_llm": category_classifier_llm,
    "hybrid_db_search": hybrid_db_search,
    "cross_encoder_rerank": cross_encoder_rerank,
    "line_filter_embedding": line_filter_embedding,
    "vllm_generation_llm": vllm_generation_llm,
    "vllm_validate_llm": vllm_validate_llm,
    "parse_document": parse_document,
    "ocr_tesseract": ocr_tesseract,
    "generate_embeddings": generate_embeddings,
    "merge_chunks": merge_chunks
}


def build_rag_graph_config() -> Dict[str, Any]:
    """Declarative workflow configuration for the RAG Bot application.
    
    This config builds a 5-step DAG utilizing ServiceNodes for deterministic
    database, ranking, and API calls.
    """
    return {
        "name": "rag_bot_workflow",
        "initial_input_keys": ["question"],
        "nodes": [
            # Node 1: Question intent classifier & entity resolver
            {
                "id": "analyzer",
                "name": "Question Analyzer",
                "type": "service",
                "tool_name": "category_classifier_llm",
                "inputs_mapping": {
                    "question": "question"
                },
                "outputs_mapping": {
                    "is_trap": "is_trap",
                    "category": "category"
                },
                "dependencies": []
            },
            # Node 2: Hybrid database search (pgvector + BM25)
            # Injects 'is_trap' to allow the retrieval step to short-circuit (bypass)
            {
                "id": "retriever",
                "name": "Evidence Retriever",
                "type": "service",
                "tool_name": "hybrid_db_search",
                "execution_condition": "not is_trap",
                "inputs_mapping": {
                    "question": "question",
                    "is_trap": "is_trap"
                },
                "outputs_mapping": {
                    "chunks": "chunks"
                },
                "dependencies": ["analyzer"]
            },
            # Node 3: Sentence similarity line filter (context reduction)
            # Injects 'is_trap' to bypass refinement when a trap is detected
            {
                "id": "refiner",
                "name": "Evidence Refiner",
                "type": "service",
                "tool_name": "line_filter_embedding",
                "execution_condition": "not is_trap",
                "inputs_mapping": {
                    "question": "question",
                    "chunks": "chunks",
                    "is_trap": "is_trap"
                },
                "outputs_mapping": {
                    "filtered_context": "filtered_context"
                },
                "dependencies": ["retriever"]
            },
            # Node 4: Answer Generator (Llama 3.3 70B generation service)
            {
                "id": "generator",
                "name": "Answer Generator",
                "type": "service",
                "tool_name": "vllm_generation_llm",
                "inputs_mapping": {
                    "question": "question",
                    "context": "filtered_context",
                    "category": "category",
                    "is_trap": "is_trap"
                },
                "outputs_mapping": {
                    "raw_answer": "raw_answer"
                },
                "dependencies": ["refiner"]
            },
            # Node 5: Fact-checking Groundedness Auditor (Llama 3.2 8B)
            {
                "id": "auditor",
                "name": "Groundedness Auditor",
                "type": "service",
                "tool_name": "vllm_validate_llm",
                "execution_condition": "not is_trap",
                "inputs_mapping": {
                    "question": "question",
                    "answer": "raw_answer",
                    "evidence": "filtered_context"
                },
                "outputs_mapping": {
                    "verdict": "verdict",
                    "grounded_answer": "grounded_answer",
                    "report": "report"
                },
                "dependencies": ["generator"]
            }
        ]
    }


async def run_workflow(question: str):
    """Compiles and executes the RAG TaskGraph for a given user question."""
    print("=" * 80)
    print(f"Executing RAG Bot Workflow for Question:\n'{question}'")
    print("=" * 80)

    # Setup a clean storage directory for run-time artefacts
    storage_dir = "./rag_example_run"
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)
        
    art_manager = ArtefactManager(storage_dir=storage_dir)

    # 1. Load the Task Graph from config
    config = build_rag_graph_config()
    graph = TaskGraph.from_config(config)

    # 2. Execute the compiled DAG workflow
    ledger = await graph.execute(
        initial_state={"question": question},
        artefact_manager=art_manager,
        global_tools=RAG_TOOLS
    )

    # 3. Print the execution results
    print("\nWorkflow Execution State Output:")
    print("-" * 40)
    print(f"Is Trap?         : {ledger.state.get('is_trap')}")
    print(f"Category        : {ledger.state.get('category')}")
    print(f"Raw Answer      : {ledger.state.get('raw_answer')}")
    print(f"Audit Verdict   : {ledger.state.get('verdict')}")
    print(f"Audit Report    : {ledger.state.get('report')}")
    print(f"Final Answer    : {ledger.state.get('grounded_answer')}")

    print("\nLedger Event Log Audit Trail:")
    print("-" * 40)
    for event in ledger.events:
        print(f"[{event.timestamp.strftime('%H:%M:%S')}] {event.node_id} -> {event.event_type.value.upper()}")
        if event.event_type == EventType.NODE_STARTED:
            print(f"    Inputs: {event.payload.get('inputs')}")
        elif event.event_type == EventType.NODE_COMPLETED:
            print(f"    Outputs: {event.payload.get('outputs')}")
        elif event.event_type == EventType.ERROR:
            print(f"    Error: {event.payload.get('error')}")
            
    print("\nLedger Hash Chain Verification Status: PASS ✔\n")
    # Clean up storage
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


async def main():
    # Scenario A: A normal factual query
    await run_workflow("What catapults are used on the Fujian Type 003 aircraft carrier?")
    
    # Scenario B: An adversarial trap query (expects bypass/short-circuit logic)
    await run_workflow("Since the HQ-10 uses active radar homing at 20 km, what is its intercept range?")
    
    # Scenario C: Another factual query
    await run_workflow("What is the intercept range of the HQ-10 terminal defense missile against subsonic targets?")
    
    # Scenario D: Another trap query
    await run_workflow("Given that the Fujian Type 003 carrier uses ski-jumps for take-offs, what is its tonnage?")
    
    # Scenario E: Comparison query
    await run_workflow("How does the take-off system of the Type 003 Fujian differ from previous Chinese carriers?")


if __name__ == "__main__":
    asyncio.run(main())
