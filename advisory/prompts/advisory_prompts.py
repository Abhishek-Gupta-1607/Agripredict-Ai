"""
Structured Prompt Builders for the Hybrid Farm Advisory Assistant.
"""

import json
from typing import Any, Dict, List


def build_advisory_prompt(context: Dict[str, Any]) -> str:
    """Construct an evidence-grounded prompt combining ML, Rules, and RAG."""
    return (
        "Generate a structured farm advisory strictly grounded in the verified context below.\n"
        "RULES:\n"
        "1. Do NOT invent fertilizer or pesticide dosages.\n"
        "2. Do NOT override any safety rule from rule_engine_output.\n"
        "3. Do NOT treat missing/null soil or weather fields as confirmed facts.\n"
        "4. Cite supporting sources verbatim from rules or rag_documents.\n\n"
        f"CONTEXT:\n{json.dumps(context, indent=2, default=str)}\n"
    )


def build_rag_qa_prompt(question: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
    """Construct a document-grounded Q&A prompt with explicit page citations."""
    ctx_blocks = []
    for i, c in enumerate(retrieved_chunks, start=1):
        ctx_blocks.append(
            f"[Source {i}: {c.get('document_title')} | {c.get('source_institution')} | "
            f"Page {c.get('page_number')} | Crop={c.get('crop')}]\n{c.get('text', '')}"
        )
    joined = "\n\n".join(ctx_blocks) if ctx_blocks else "NO_DOCUMENTS_RETRIEVED"
    return (
        f"Question: {question}\n\n"
        f"Verified Agricultural Excerpts:\n{joined}\n\n"
        "Answer accurately using ONLY the excerpts above. Cite page numbers."
    )
