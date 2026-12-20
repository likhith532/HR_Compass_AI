from types import SimpleNamespace

import numpy as np
import embeddings


def test_embed_texts_uses_hosted_embeddings_and_normalizes(monkeypatch):
    class FakeEmbeddings:
        def create(self, **kwargs):
            assert kwargs["model"] == "text-embedding-3-small"
            assert kwargs["dimensions"] == 384
            assert kwargs["input"] == ["policy one", "policy two"]
            return SimpleNamespace(data=[
                SimpleNamespace(index=0, embedding=[1.0] + [0.0] * 383),
                SimpleNamespace(index=1, embedding=[0.0, 2.0] + [0.0] * 382),
            ])

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["api_key"] == "test-key"
            self.embeddings = FakeEmbeddings()

    monkeypatch.setattr(embeddings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", FakeClient)
    vectors = embeddings.embed_texts(["policy one", "policy two"])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0])


def test_chunk_text_returns_chunks():
    chunks = embeddings.chunk_text("Annual leave is 21 days. Sick leave is 12 days.", chunk_size=24, overlap=4)
    assert chunks
    assert "Annual leave" in chunks[0]
