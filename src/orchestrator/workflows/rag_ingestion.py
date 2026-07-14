from orchestrator.workflows.registry import WorkflowRegistry

RAG_INGESTION_CONFIG = {
    "name": "rag_ingestion_workflow",
    "initial_input_keys": ["file_path", "document_id"],
    "nodes": [
        # Node 1: Document Parser
        {
            "id": "parser",
            "name": "Document Parser",
            "type": "service",
            "tool_name": "parse_document",
            "inputs_mapping": {
                "file_path": "file_path",
                "document_id": "document_id"
            },
            "outputs_mapping": {
                "parser_chunks": "chunks",
                "needs_ocr": "needs_ocr"
            },
            "dependencies": []
        },
        # Node 2: OCR Service (runs conditionally if needs_ocr is True)
        {
            "id": "ocr",
            "name": "OCR Service",
            "type": "service",
            "tool_name": "ocr_tesseract",
            "inputs_mapping": {
                "file_path": "file_path",
                "needs_ocr": "needs_ocr"
            },
            "outputs_mapping": {
                "ocr_chunk": "ocr_chunk"
            },
            "dependencies": ["parser"]
        },
        # Node 3: Chunk Merger
        {
            "id": "merger",
            "name": "Chunk Merger",
            "type": "service",
            "tool_name": "merge_chunks",
            "inputs_mapping": {
                "parser_chunks": "parser_chunks",
                "ocr_chunk": "ocr_chunk"
            },
            "outputs_mapping": {
                "merged_chunks": "merged_chunks"
            },
            "dependencies": ["parser", "ocr"]
        },
        # Node 4: Embedding Generator
        {
            "id": "embeddings",
            "name": "Embedding Generator",
            "type": "service",
            "tool_name": "generate_embeddings",
            "inputs_mapping": {
                "chunks": "merged_chunks"
            },
            "outputs_mapping": {
                "vectors": "vectors"
            },
            "dependencies": ["merger"]
        }
    ]
}

WorkflowRegistry.register(RAG_INGESTION_CONFIG)
