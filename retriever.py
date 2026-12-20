"""FAISS storage and retrieval layer for HRCompassAI."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import json

import faiss
import numpy as np

from config import EMBEDDING_DIMENSION, EMBEDDING_MARKER_PATH, EMBEDDING_MODEL_NAME, EMBEDDING_PROVIDER
from embeddings import encode_query, embed_chunks

TOP_K = 2
SIMILARITY_THRESHOLD = 0.20


def _embedding_signature() -> Dict[str, Any]:
    return {
        "provider": EMBEDDING_PROVIDER,
        "model": EMBEDDING_MODEL_NAME,
        "dimension": EMBEDDING_DIMENSION,
        "version": 1,
    }


def save_metadata(chunk_records: List[Dict[str, Any]], metadata_path: Path) -> None:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(chunk_records, f, ensure_ascii=False, indent=2)


def load_metadata(metadata_path: Path) -> List[Dict[str, Any]]:
    if not metadata_path.exists():
        return []
    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_faiss_index(chunk_records: List[Dict[str, Any]]) -> faiss.Index:
    vectors = embed_chunks(chunk_records)
    if vectors.size == 0:
        raise ValueError("No chunk embeddings available to build index.")
    if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError("Embedding provider returned vectors with an unexpected dimension.")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_faiss_index(index: faiss.Index, index_path: Path) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))


def load_faiss_index(index_path: Path) -> faiss.Index | None:
    if not index_path.exists() or not EMBEDDING_MARKER_PATH.exists():
        return None
    try:
        signature = json.loads(EMBEDDING_MARKER_PATH.read_text(encoding="utf-8"))
        if signature != _embedding_signature():
            return None
        index = faiss.read_index(str(index_path))
        return index if index.d == EMBEDDING_DIMENSION else None
    except (OSError, ValueError, RuntimeError):
        return None


def upsert_index(
    chunk_records: List[Dict[str, Any]],
    index_path: Path,
    metadata_path: Path,
) -> faiss.Index:
    index = build_faiss_index(chunk_records)
    save_faiss_index(index, index_path)
    save_metadata(chunk_records, metadata_path)
    EMBEDDING_MARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    EMBEDDING_MARKER_PATH.write_text(
        json.dumps(_embedding_signature(), sort_keys=True), encoding="utf-8"
    )
    return index


def retrieve_chunks(
    query: str,
    index: faiss.Index,
    chunk_records: List[Dict[str, Any]],
    top_k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
) -> List[Dict[str, Any]]:
    q_vec = encode_query(query)
    search_k = min(max(top_k * 4, top_k), len(chunk_records))
    scores, indices = index.search(q_vec, search_k)
    results: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, int, int]] = set()
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        similarity = float(score)
        if similarity < threshold:
            continue
        row = chunk_records[idx]
        key = (row["source"], int(row["page"]), int(row.get("chunk_index", 0)))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        confidence = max(0, min(100, int(similarity * 100)))
        results.append({
            "text": row["text"], "source": row["source"], "page": row["page"],
            "chunk_index": row.get("chunk_index", 0), "similarity": similarity,
            "confidence": confidence / 100.0,
        })
        if len(results) >= top_k:
            break
    return results


def confidence_label(similarity: float) -> str:
    if similarity >= 0.65:
        return "High"
    if similarity >= 0.45:
        return "Medium"
    return "Low"
