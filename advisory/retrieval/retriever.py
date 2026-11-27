"""
High-Level Agricultural Knowledge Retriever wrapping FAISS Vector Store.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from advisory.retrieval.vector_store import DEFAULT_INDEX_DIR, FaissVectorStore


class AgriculturalRetriever:
    """Retrieves verified, page-cited agricultural chunks from the FAISS index."""

    def __init__(self, index_dir: Path = DEFAULT_INDEX_DIR) -> None:
        self.index_dir = Path(index_dir)
        self.store = FaissVectorStore.load(self.index_dir)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        crop: Optional[str] = None,
        season: Optional[str] = None,
        min_score: float = 0.15,
    ) -> List[Dict[str, Any]]:
        """Return ranked document chunks or [] when no verified match exceeds min_score."""
        return self.store.search(
            query=query,
            top_k=top_k,
            crop=crop,
            season=season,
            min_score=min_score,
        )
