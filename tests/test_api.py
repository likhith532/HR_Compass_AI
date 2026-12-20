import io

import app as api


def test_health_endpoint_is_available():
    response = api.app.test_client().get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_admin_endpoints_reject_missing_token(monkeypatch):
    monkeypatch.setattr(api, "ADMIN_API_TOKEN", "a" * 40)
    response = api.app.test_client().get("/api/admin/documents")
    assert response.status_code == 401


def test_admin_session_verifies_token(monkeypatch):
    monkeypatch.setattr(api, "ADMIN_API_TOKEN", "b" * 40)
    client = api.app.test_client()
    assert client.post("/api/admin/session", json={"token": "wrong"}).status_code == 401
    response = client.post("/api/admin/session", json={"token": "b" * 40})
    assert response.status_code == 200
    assert response.get_json()["authenticated"] is True


def test_upload_sanitizes_names_and_requires_auth(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "ADMIN_API_TOKEN", "c" * 40)
    monkeypatch.setattr(api, "DOCUMENTS_DIR", tmp_path / "documents")
    monkeypatch.setattr(api, "FAISS_INDEX_PATH", tmp_path / "index.faiss")
    monkeypatch.setattr(api, "METADATA_STORE_PATH", tmp_path / "metadata.json")
    api.DOCUMENTS_DIR.mkdir()
    response = api.app.test_client().post(
        "/api/admin/upload",
        headers={"Authorization": f"Bearer {'c' * 40}"},
        data={"files": (io.BytesIO(b"policy text"), "../policy.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 201
    assert (api.DOCUMENTS_DIR / "policy.txt").read_bytes() == b"policy text"


def test_upload_rejects_unsupported_extension(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "ADMIN_API_TOKEN", "d" * 40)
    monkeypatch.setattr(api, "DOCUMENTS_DIR", tmp_path / "documents")
    api.DOCUMENTS_DIR.mkdir()
    response = api.app.test_client().post(
        "/api/admin/upload",
        headers={"Authorization": f"Bearer {'d' * 40}"},
        data={"files": (io.BytesIO(b"not allowed"), "payload.exe")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400

def test_chat_rejects_missing_query():
    response = api.app.test_client().post("/api/chat", json={})
    assert response.status_code == 400
    assert "query is required" in response.get_json()["error"]


def test_chat_rejects_unknown_role():
    response = api.app.test_client().post(
        "/api/chat", json={"query": "What is annual leave?", "role": "Root"}
    )
    assert response.status_code == 400


def test_unknown_api_route_returns_json_404():
    response = api.app.test_client().get("/api/not-a-real-endpoint")
    assert response.status_code == 404
    assert response.is_json
