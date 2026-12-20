"""FAISS storage and hybrid query-time retrieval for HRCompassAI.

Retrieval reranking operates on the existing metadata and FAISS vectors. It does
not change the embedding signature or require an index rebuild.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import json
import re

import faiss
import numpy as np

from config import EMBEDDING_DIMENSION, EMBEDDING_MARKER_PATH, EMBEDDING_MODEL_NAME, EMBEDDING_PROVIDER
from embeddings import encode_query, embed_chunks

TOP_K = 3
SIMILARITY_THRESHOLD = 0.20

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "can", "could", "do", "does",
    "for", "from", "get", "give", "how", "i", "in", "is", "it", "me", "my",
    "of", "on", "or", "our", "please", "the", "their", "them", "there", "these",
    "they", "this", "to", "us", "was", "we", "what", "when", "where", "which",
    "who", "why", "with", "would", "you", "your",
}
_TOKEN_ALIASES = {
    "vacation": "leave", "holidays": "leave", "holiday": "leave",
    "criteria": "criterion", "reviews": "review", "days": "day",
    "entitled": "entitlement", "entitlements": "entitlement",
}


def _tokens(value: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", value.lower())
    return {
        _TOKEN_ALIASES.get(word, word)
        for word in words
        if len(word) > 1 and word not in _STOP_WORDS
    }


def _lexical_relevance(query: str, text: str) -> float:
    query_terms = _tokens(query)
    if not query_terms:
        return 0.0
    text_terms = _tokens(text)
    overlap = len(query_terms & text_terms)
    coverage = overlap / len(query_terms)
    # Reward exact multi-word phrases without letting a single generic word
    # dominate the ranking.
    q = " ".join(re.findall(r"[a-z0-9]+", query.lower()))
    t = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    phrase_bonus = 0.12 if len(q) >= 5 and q in t else 0.0
    return min(1.0, coverage + phrase_bonus)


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
    """Retrieve vector candidates, then rerank with lexical evidence.

    The original FAISS index and metadata remain untouched. Lexical evidence
    reduces broad, noisy matches from the small offline feature-hash model.
    """
    if not query.strip() or not chunk_records or index.ntotal == 0:
        return []
    q_vec = encode_query(query)
    search_k = min(max(top_k * 8, top_k), len(chunk_records), index.ntotal)
    scores, indices = index.search(q_vec, search_k)
    ranked: List[Tuple[float, float, float, int, Dict[str, Any]]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunk_records):
            continue
        similarity = float(score)
        if similarity < threshold:
            continue
        row = chunk_records[idx]
        lexical = _lexical_relevance(query, str(row.get("text", "")))
        # Require at least some lexical support; this prevents semantically
        # vague chunks from being treated as policy evidence.
        if lexical < 0.20:
            continue
        relevance = (0.62 * max(0.0, min(1.0, similarity))) + (0.38 * lexical)
        ranked.append((relevance, similarity, lexical, int(idx), row))

    ranked.sort(key=lambda item: (item[0], item[2], item[1]), reverse=True)
    results: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, int, int]] = set()
    for relevance, similarity, lexical, _idx, row in ranked:
        key = (str(row.get("source", "")), int(row.get("page", 1)), int(row.get("chunk_index", 0)))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        results.append({
            "text": row["text"],
            "source": row["source"],
            "page": row["page"],
            "chunk_index": row.get("chunk_index", 0),
            "similarity": similarity,
            "lexical_relevance": round(lexical, 4),
            "relevance": round(relevance, 4),
            # This is an evidence/relevance score, not a statistical probability.
            "confidence": round(max(0.0, min(1.0, relevance)), 4),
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
