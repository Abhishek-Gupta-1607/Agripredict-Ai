"""
FAISS Vector Store & Embedding Abstraction for Agricultural Knowledge RAG.

Supports:
  1. SentenceTransformers (`all-MiniLM-L6-v2`) when explicitly enabled and cached/online
  2. Deterministic offline Dense Semantic Projection (TF-IDF + TruncatedSVD 256-dim)
     stored in FAISS IndexFlatIP so indexing & retrieval work reliably offline and in CI.
"""

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import faiss
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from advisory.rag.document_processor import DocumentChunk


DEFAULT_INDEX_DIR = Path(__file__).resolve().parents[1] / "rag" / "index"


class BaseEmbedder(ABC):
    """Abstract embedder interface."""

    @property
    @abstractmethod
    def embedder_name(self) -> str:
        """Identifier for saved metadata."""

    @abstractmethod
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit (if needed) and encode texts into float32 L2-normalized vectors."""

    @abstractmethod
    def transform(self, texts: List[str]) -> np.ndarray:
        """Encode query texts into float32 L2-normalized vectors."""


class TfidfSVDEmbedder(BaseEmbedder):
    """Fast, offline-safe L2-normalized dense semantic embedder (TF-IDF + SVD)."""

    def __init__(self, n_components: int = 256) -> None:
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            stop_words="english",
            sublinear_tf=True,
        )
        self.svd: Optional[TruncatedSVD] = None
        self.normalizer = Normalizer(copy=False)

    @property
    def embedder_name(self) -> str:
        return f"tfidf_svd_{self.n_components}"

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        tfidf_mat = self.vectorizer.fit_transform(texts)
        n_comp = min(self.n_components, max(2, tfidf_mat.shape[1] - 1), max(2, len(texts) - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = self.svd.fit_transform(tfidf_mat)
        normed = self.normalizer.fit_transform(dense)
        return np.asarray(normed, dtype=np.float32)

    def transform(self, texts: List[str]) -> np.ndarray:
        if self.svd is None:
            raise RuntimeError("TfidfSVDEmbedder must be fitted before transform().")
        tfidf_mat = self.vectorizer.transform(texts)
        dense = self.svd.transform(tfidf_mat)
        normed = self.normalizer.transform(dense)
        return np.asarray(normed, dtype=np.float32)


class SentenceTransformerEmbedder(BaseEmbedder):
    """HuggingFace SentenceTransformers wrapper (e.g., all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    @property
    def embedder_name(self) -> str:
        return f"sentence_transformer:{self.model_name}"

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        return self.transform(texts)

    def transform(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)


class FaissVectorStore:
    """Persistent FAISS IndexFlatIP store paired with chunk metadata."""

    def __init__(
        self,
        index: faiss.Index,
        chunks: List[Dict[str, Any]],
        embedder: BaseEmbedder,
    ) -> None:
        self.index = index
        self.chunks = chunks
        self.embedder = embedder

    @classmethod
    def build_from_chunks(
        cls,
        chunks: List[DocumentChunk],
        use_sentence_transformer: bool = False,
        st_model_name: str = "all-MiniLM-L6-v2",
    ) -> "FaissVectorStore":
        if not chunks:
            raise ValueError("Cannot build FAISS index from empty chunk list.")

        texts = [c.text for c in chunks]
        embedder: BaseEmbedder
        if use_sentence_transformer:
            embedder = SentenceTransformerEmbedder(model_name=st_model_name)
        else:
            embedder = TfidfSVDEmbedder(n_components=256)

        vectors = embedder.fit_transform(texts)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        chunk_dicts = [c.to_dict() for c in chunks]
        return cls(index=index, chunks=chunk_dicts, embedder=embedder)

    def save(self, index_dir: Path = DEFAULT_INDEX_DIR) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "agronomy.faiss"))
        with open(index_dir / "chunks_metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f)
        joblib.dump(self.embedder, index_dir / "embedder.joblib")
        with open(index_dir / "index_info.json", "w") as f:
            json.dump(
                {
                    "chunk_count": len(self.chunks),
                    "dimension": int(self.index.d),
                    "embedder": self.embedder.embedder_name,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, index_dir: Path = DEFAULT_INDEX_DIR) -> "FaissVectorStore":
        index_dir = Path(index_dir)
        if not (index_dir / "agronomy.faiss").exists():
            raise FileNotFoundError(f"FAISS index not found in {index_dir}.")
        index = faiss.read_index(str(index_dir / "agronomy.faiss"))
        with open(index_dir / "chunks_metadata.json", "r", encoding="utf-8") as f:
            chunks = json.load(f)
        embedder = joblib.load(index_dir / "embedder.joblib")
        return cls(index=index, chunks=chunks, embedder=embedder)

    def search(
        self,
        query: str,
        top_k: int = 5,
        crop: Optional[str] = None,
        season: Optional[str] = None,
        min_score: float = 0.15,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-k chunks matching `query` with optional crop/season re-ranking
        and minimum similarity threshold to suppress irrelevant hallucinations.
        """
        if not query or not query.strip():
            return []

        q_vec = self.embedder.transform([query])
        fetch_k = min(max(top_k * 8, 40), len(self.chunks))
        scores, indices = self.index.search(q_vec, fetch_k)

        generic_words = {
            "can", "you", "for", "the", "and", "with", "what", "when", "where",
            "which", "how", "why", "who", "are", "was", "were", "have", "has",
            "had", "will", "would", "could", "should", "this", "that", "from",
            "into", "about", "please", "tell", "give", "show", "make", "help",
            "list", "explain", "need", "want", "know", "best", "good",
        }
        q_tokens = [
            w.lower().strip("?.,!:;\"'()")
            for w in query.split()
            if len(w.strip("?.,!:;\"'()")) >= 3
        ]
        meaningful_tokens = {w for w in q_tokens if w not in generic_words}

        # Check TF-IDF OOV ratio when using TfidfSVDEmbedder so off-topic queries
        # like "reverse a linked list" (only "list" in corpus) don't false-match.
        if hasattr(self.embedder, "vectorizer") and meaningful_tokens:
            vocab = self.embedder.vectorizer.vocabulary_
            in_vocab_count = sum(1 for tok in meaningful_tokens if tok in vocab)
            if in_vocab_count == 0:
                return []
            if len(meaningful_tokens) >= 2 and (in_vocab_count / len(meaningful_tokens)) < 0.45:
                return []

        candidates: List[Dict[str, Any]] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            if float(raw_score) < min_score:
                continue

            chunk = dict(self.chunks[idx])
            score = float(raw_score)
            text_lower = chunk.get("text", "").lower()
            term_hits = sum(1 for t in meaningful_tokens if t in text_lower)

            # Require at least one meaningful query token in the chunk when query has meaningful words
            if meaningful_tokens and term_hits == 0:
                continue

            # Apply crop/season metadata & lexical boosts ONLY after passing relevance threshold
            if crop and chunk.get("crop", "").lower() == crop.strip().lower():
                score += 0.15
            if season and chunk.get("season", "").lower() == season.strip().lower():
                score += 0.05
            score += min(0.15, 0.04 * term_hits)

            chunk["similarity_score"] = round(float(raw_score), 4)
            chunk["rank_score"] = round(score, 4)
            candidates.append(chunk)

        candidates.sort(key=lambda c: c["rank_score"], reverse=True)
        return candidates[:top_k]
