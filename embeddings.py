"""Document loading, chunking, and offline feature-hashing embeddings."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import hashlib
import re

import docx
import numpy as np
import pdfplumber

from config import EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME, EMBEDDING_PROVIDER, OPENAI_API_KEY
from utils import clean_text

DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 50
EMBEDDING_BATCH_SIZE = 64
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"


def load_pdf(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                rows.append({"text": text, "source": path.name, "page": page_num})
    return rows


def load_docx(path: Path) -> List[Dict[str, Any]]:
    doc = docx.Document(str(path))
    content = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    text = clean_text(content)
    return [{"text": text, "source": path.name, "page": 1}] if text else []


def load_txt(path: Path) -> List[Dict[str, Any]]:
    text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    return [{"text": text, "source": path.name, "page": 1}] if text else []


def load_document(path: Path) -> List[Dict[str, Any]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext in {".docx", ".doc"}:
        return load_docx(path)
    if ext == ".txt":
        return load_txt(path)
    return []


def load_all_documents(documents_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if documents_dir.exists():
        for path in sorted(documents_dir.iterdir()):
            if path.is_file():
                rows.extend(load_document(path))
    return rows


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size")
    chunks: List[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            window_start = max(start, end - 80)
            window = text[window_start:min(text_len, end + 80)]
            matches = list(re.finditer(r"[.!?]\s", window))
            if matches:
                end = window_start + matches[-1].end()
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start = max(start + 1, end - overlap)
    return chunks


def build_chunk_records(
    pages: List[Dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for page in pages:
        for i, chunk in enumerate(chunk_text(page["text"], chunk_size, overlap)):
            records.append({
                "text": chunk, "source": page["source"],
                "page": page["page"], "chunk_index": i,
            })
    return records


def _local_hash_vector(text: str) -> np.ndarray:
    """Deterministic signed feature hashing; no model download or network required."""
    vector = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
    normalized = clean_text(text).lower()
    words = re.findall(r"[a-z0-9]+", normalized)
    features = [(word, 1.5) for word in words]
    padded = f"  {' '.join(words)}  "
    for width in (3, 4, 5):
        features.extend((padded[i:i + width], 0.35) for i in range(max(0, len(padded) - width + 1)))
    for feature, weight in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, "little")
        index = number % EMBEDDING_DIMENSION
        sign = 1.0 if (number >> 8) & 1 else -1.0
        vector[index] += sign * weight
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector


def embed_texts(texts: List[str], model_name: str | None = None) -> np.ndarray:
    """Embed locally by default; use the configured hosted model only when explicitly selected."""
    if not texts:
        return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
    if EMBEDDING_PROVIDER in {"local_hash", "hashing", "offline"}:
        return np.vstack([_local_hash_vector(text) for text in texts]).astype(np.float32)
    if EMBEDDING_PROVIDER != "openai":
        raise RuntimeError(f"Unsupported EMBEDDING_PROVIDER: {EMBEDDING_PROVIDER}")
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
    from openai import OpenAI

    # The offline model label is not a valid OpenAI model. When the provider is
    # explicitly switched to OpenAI without a separate model override, use the
    # supported OpenAI embedding default instead.
    selected_model = model_name or (
        EMBEDDING_MODEL_NAME
        if EMBEDDING_MODEL_NAME != "hrcompass-feature-hash-v1"
        else DEFAULT_OPENAI_EMBEDDING_MODEL
    )
    client = OpenAI(api_key=OPENAI_API_KEY, timeout=30.0, max_retries=1)
    vectors: List[List[float] | None] = [None] * len(texts)
    for offset in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[offset:offset + EMBEDDING_BATCH_SIZE]
        response = client.embeddings.create(
            model=selected_model, input=batch, dimensions=EMBEDDING_DIMENSION,
            encoding_format="float",
        )
        for item in response.data:
            vectors[offset + item.index] = item.embedding
    if any(vector is None for vector in vectors):
        raise RuntimeError("Embedding provider returned an incomplete batch")
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.divide(matrix, np.maximum(norms, 1e-12), out=matrix)
    return matrix


def embed_chunks(chunk_records: List[Dict[str, Any]], model_name: str | None = None) -> np.ndarray:
    return embed_texts([row["text"] for row in chunk_records], model_name=model_name)


def encode_query(query: str, model_name: str | None = None) -> np.ndarray:
    return embed_texts([clean_text(query)], model_name=model_name)
