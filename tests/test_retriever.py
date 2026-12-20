import faiss
import numpy as np

import retriever


def test_retrieval_reranks_annual_leave_above_unrelated_chunks(monkeypatch):
    records = [
        {"text": "Employees are entitled to 21 days of paid annual leave per calendar year.", "source": "policy.txt", "page": 1, "chunk_index": 0},
        {"text": "Employees are entitled to 12 days of paid sick leave per year.", "source": "policy.txt", "page": 1, "chunk_index": 1},
        {"text": "The company provides health insurance and other benefits.", "source": "policy.txt", "page": 2, "chunk_index": 0},
    ]
    vectors = np.asarray([[1, 0], [0.9, 0.1], [0.8, 0.2]], dtype=np.float32)
    index = faiss.IndexFlatIP(2)
    index.add(vectors)
    monkeypatch.setattr(retriever, "encode_query", lambda _query: np.asarray([[1, 0]], dtype=np.float32))

    results = retriever.retrieve_chunks(
        "How many annual leave days do employees get?", index, records, top_k=2, threshold=0.2
    )
    assert results
    assert "annual leave" in results[0]["text"].lower()
    assert results[0]["source"] == "policy.txt"
    assert results[0]["page"] == 1
    assert results[0]["confidence"] > 0


def test_retrieval_rejects_chunks_without_lexical_evidence(monkeypatch):
    records = [
        {"text": "The organization provides a broad set of employee benefits.", "source": "policy.txt", "page": 1, "chunk_index": 0},
    ]
    index = faiss.IndexFlatIP(2)
    index.add(np.asarray([[1, 0]], dtype=np.float32))
    monkeypatch.setattr(retriever, "encode_query", lambda _query: np.asarray([[1, 0]], dtype=np.float32))

    results = retriever.retrieve_chunks(
        "What is the international travel reimbursement limit?", index, records, top_k=2, threshold=0.2
    )
    assert results == []
