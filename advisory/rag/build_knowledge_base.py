"""
CLI script to extract PAU agricultural PDFs and build the FAISS RAG knowledge index.

Usage:
    python -m advisory.rag.build_knowledge_base
"""

import os
from advisory.rag.document_processor import DEFAULT_DOCS_DIR, load_all_agricultural_chunks
from advisory.retrieval.vector_store import DEFAULT_INDEX_DIR, FaissVectorStore


def build_knowledge_base(use_sentence_transformer: bool = False) -> dict:
    chunks = load_all_agricultural_chunks(DEFAULT_DOCS_DIR)
    store = FaissVectorStore.build_from_chunks(
        chunks, use_sentence_transformer=use_sentence_transformer
    )
    store.save(DEFAULT_INDEX_DIR)
    return {
        "total_chunks": len(chunks),
        "dimension": int(store.index.d),
        "embedder": store.embedder.embedder_name,
        "documents": sorted({c.document_id for c in chunks}),
        "crops_tagged": sorted({c.crop for c in chunks}),
    }


if __name__ == "__main__":
    use_st = os.getenv("USE_SENTENCE_TRANSFORMERS", "0") == "1"
    print("Building AgriPredict AI FAISS Knowledge Base from PAU documents...")
    info = build_knowledge_base(use_sentence_transformer=use_st)
    print(f"  Documents indexed: {info['documents']}")
    print(f"  Total chunks:      {info['total_chunks']:,}")
    print(f"  Vector dim:        {info['dimension']} ({info['embedder']})")
    print(f"  Crops tagged:      {info['crops_tagged']}")
