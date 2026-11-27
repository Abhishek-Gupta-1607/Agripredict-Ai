"""
PDF Document Ingestion, Cleaning, Chunking, and Metadata Tagging using PyMuPDF.

Extracts verified text from PAU Kharif 2026 and PAU Rabi 2025-26 manuals,
preserving page numbers, source institution, publication date, crop, season,
and topic metadata for grounded RAG citations.
"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import pymupdf


DEFAULT_DOCS_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "external" / "agricultural_documents"
)

# Verified document registry matching actual files in data/external/agricultural_documents/
DOCUMENT_REGISTRY: Dict[str, Dict[str, str]] = {
    "pau_kharif.pdf": {
        "document_id": "PAU_KHARIF_2026",
        "document_title": "Package of Practices for Crops of Punjab - Kharif 2026 (Vol. 43, No. 1)",
        "source_institution": "Punjab Agricultural University (PAU), Ludhiana",
        "publication_date": "2026-03",
        "region": "Punjab",
        "season": "Kharif",
    },
    "pau_rabi.pdf": {
        "document_id": "PAU_RABI_2025_26",
        "document_title": "Package of Practices for Crops of Punjab - Rabi 2025-26 (Vol. 42, No. 2)",
        "source_institution": "Punjab Agricultural University (PAU), Ludhiana",
        "publication_date": "2025-08",
        "region": "Punjab",
        "season": "Rabi",
    },
}

CROP_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Wheat": ("wheat", "pbw ", "hd ", "unnat pbw"),
    "Rice": ("rice", "paddy", "basmati", "dsr", "pr 126", "pr 131"),
    "Maize": ("maize", "pmh ", "spring maize"),
    "Cotton": ("cotton", "bt cotton", "narma", "whitefly", "pink bollworm"),
    "Sugarcane": ("sugarcane", "ratoon", "coj ", "copb "),
    "Soybean": ("soybean", "soyabean"),
    "Groundnut": ("groundnut",),
    "Mustard": ("mustard", "rapeseed", "raya", "gobhi sarson", "toria"),
    "Chickpea": ("gram", "chickpea", "kabuli gram", "desi gram"),
    "Pigeon Pea": ("arhar", "pigeon pea", "pigeonpea", "tur"),
}

TOPIC_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "fertilizer_and_soil": ("fertilizer", "urea", "dap", "phosphorus", "potassium", "soil test", "npk", "zinc", "kallar"),
    "irrigation": ("irrigation", "kiara", "water", "moisture", "drainage", "tensiometer"),
    "sowing_and_varieties": ("variety", "varieties", "sowing", "seed rate", "seed treatment", "nursery"),
    "weed_and_pest_management": ("weed", "herbicide", "disease", "rust", "blight", "insect", "pest"),
}


@dataclass
class DocumentChunk:
    """Single text chunk with full citation metadata."""

    chunk_id: str
    document_id: str
    document_title: str
    source_institution: str
    publication_date: str
    page_number: int
    crop: str
    region: str
    season: str
    topic: str
    text: str

    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "source_institution": self.source_institution,
            "publication_date": self.publication_date,
            "page_number": self.page_number,
            "crop": self.crop,
            "region": self.region,
            "season": self.season,
            "topic": self.topic,
            "text": self.text,
        }


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace, de-hyphenate line breaks, and remove noisy page artifacts."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"-\n([a-zA-Z])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def infer_crop_and_topic(text: str) -> Tuple[str, str]:
    """Infer primary crop and agronomic topic from chunk/page text."""
    lower = text.lower()
    detected_crop = "General"
    best_hits = 0
    for crop_name, keywords in CROP_KEYWORDS.items():
        hits = sum(lower.count(kw) for kw in keywords)
        if hits > best_hits:
            best_hits = hits
            detected_crop = crop_name

    detected_topic = "general_agronomy"
    best_topic_hits = 0
    for topic_name, keywords in TOPIC_KEYWORDS.items():
        hits = sum(lower.count(kw) for kw in keywords)
        if hits > best_topic_hits:
            best_topic_hits = hits
            detected_topic = topic_name

    return detected_crop, detected_topic


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """Split text into overlapping character chunks respecting word/line boundaries."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            split_pos = text.rfind("\n", start + chunk_size // 2, end)
            if split_pos == -1:
                split_pos = text.rfind(" ", start + chunk_size // 2, end)
            if split_pos > start:
                end = split_pos
        piece = text[start:end].strip()
        if len(piece) >= 60:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_chunks_from_pdf(
    pdf_path: Path,
    doc_meta: Optional[Dict[str, str]] = None,
    chunk_size: int = 800,
    overlap: int = 120,
) -> List[DocumentChunk]:
    """Extract cleaned overlapping chunks with metadata from a PDF file."""
    pdf_path = Path(pdf_path)
    meta = doc_meta or DOCUMENT_REGISTRY.get(
        pdf_path.name,
        {
            "document_id": pdf_path.stem.upper(),
            "document_title": pdf_path.stem,
            "source_institution": "Verified Agricultural Document",
            "publication_date": "unknown",
            "region": "India",
            "season": "All",
        },
    )

    chunks: List[DocumentChunk] = []
    doc = pymupdf.open(pdf_path)
    try:
        for page_idx in range(len(doc)):
            raw = doc[page_idx].get_text("text")
            cleaned = clean_extracted_text(raw)
            if len(cleaned) < 80:
                continue
            page_chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)
            for c_idx, c_text in enumerate(page_chunks):
                crop, topic = infer_crop_and_topic(c_text)
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{meta['document_id']}_p{page_idx+1}_c{c_idx+1}",
                        document_id=meta["document_id"],
                        document_title=meta["document_title"],
                        source_institution=meta["source_institution"],
                        publication_date=meta["publication_date"],
                        page_number=page_idx + 1,
                        crop=crop,
                        region=meta["region"],
                        season=meta["season"],
                        topic=topic,
                        text=c_text,
                    )
                )
    finally:
        doc.close()

    return chunks


def load_all_agricultural_chunks(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    chunk_size: int = 800,
    overlap: int = 120,
) -> List[DocumentChunk]:
    """Load and chunk all PDF and TXT documents in `docs_dir`."""
    docs_dir = Path(docs_dir)
    all_chunks: List[DocumentChunk] = []
    for pdf_file in sorted(docs_dir.glob("*.pdf")):
        all_chunks.extend(
            extract_chunks_from_pdf(
                pdf_file, chunk_size=chunk_size, overlap=overlap
            )
        )
    for txt_file in sorted(docs_dir.glob("*.txt")):
        raw = txt_file.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_extracted_text(raw)
        for c_idx, c_text in enumerate(chunk_text(cleaned, chunk_size, overlap)):
            crop, topic = infer_crop_and_topic(c_text)
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{txt_file.stem.upper()}_p1_c{c_idx+1}",
                    document_id=txt_file.stem.upper(),
                    document_title=txt_file.stem.replace("_", " ").title(),
                    source_institution="Local Agricultural Document",
                    publication_date="unknown",
                    page_number=1,
                    crop=crop,
                    region="India",
                    season="All",
                    topic=topic,
                    text=c_text,
                )
            )
    return all_chunks
