import faiss
import numpy as np
import retriever


def _index_for(count):
    index = faiss.IndexFlatIP(2)
    vectors = np.zeros((count, 2), dtype=np.float32)
    if count:
        vectors[0, 0] = 1.0
    index.add(vectors)
    return index


def test_lexical_scan_recovers_annual_leave_when_faiss_candidate_is_wrong(monkeypatch):
    records = [
        {"text": "Employees are entitled to 12 days of paid sick leave per year.", "source": "policy.txt", "page": 1, "chunk_index": 0},
        {"text": "Employees are entitled to 21 days of paid annual leave per calendar year.", "source": "policy.txt", "page": 1, "chunk_index": 1},
        {"text": "Unused annual leave can be carried forward up to a maximum of 10 days.", "source": "policy.txt", "page": 1, "chunk_index": 2},
    ]
    monkeypatch.setattr(retriever, "encode_query", lambda _query: np.asarray([[1, 0]], dtype=np.float32))
    results = retriever.retrieve_chunks("How many annual leave days are employees entitled to per year?", _index_for(3), records, top_k=3, threshold=0.2)
    assert results and "annual leave" in results[0]["text"].lower()
    assert all("sick leave" not in row["text"].lower() for row in results)


def test_annual_leave_question_ranks_both_entitlement_and_carry_forward():
    records = [
        {"text": "Employees are entitled to 21 days of paid annual leave per calendar year.", "source": "policy.txt", "page": 1, "chunk_index": 0},
        {"text": "Unused annual leave can be carried forward up to a maximum of 10 days.", "source": "policy.txt", "page": 1, "chunk_index": 1},
        {"text": "Employees are entitled to 12 days of paid sick leave per year.", "source": "policy.txt", "page": 1, "chunk_index": 2},
    ]
    results = retriever.retrieve_chunks("What are the annual leave entitlement and carry-forward rules?", _index_for(3), records, top_k=3, threshold=0.2)
    joined = " ".join(row["text"] for row in results)
    assert "21 days" in joined and "10 days" in joined
    assert all("sick leave" not in row["text"].lower() for row in results)


def test_retrieval_rejects_chunks_without_lexical_evidence():
    records = [{"text": "The organization provides a broad set of employee benefits.", "source": "policy.txt", "page": 1, "chunk_index": 0}]
    assert retriever.retrieve_chunks("What is the international travel reimbursement limit?", _index_for(1), records, top_k=2, threshold=0.2) == []
