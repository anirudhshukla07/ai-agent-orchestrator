from orchestrator.workflows.registry import WorkflowRegistry

RAG_BOT_CONFIG = {
    "name": "rag_bot_workflow",
    "initial_input_keys": ["question", "session_id"],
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
                "is_trap": "is_trap",
                "session_id": "session_id"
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

WorkflowRegistry.register(RAG_BOT_CONFIG)
