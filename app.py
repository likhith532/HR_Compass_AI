"""Flask API for HRCompassAI, with protected admin operations."""
from __future__ import annotations

import hmac
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from config import (
    ADMIN_API_TOKEN, ALLOWED_ORIGINS, DOCUMENTS_DIR, FAISS_INDEX_PATH,
    MAX_CONTENT_LENGTH, METADATA_STORE_PATH, ROLES, BASE_DIR,
)
from embeddings import load_all_documents, build_chunk_records
from retriever import (
    load_faiss_index, load_metadata, retrieve_chunks, upsert_index,
    SIMILARITY_THRESHOLD, TOP_K,
)
from utils import build_context, extract_unique_sources

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_UPLOAD_FILES = 10
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
CORS(app, resources={r"/api/*": {"origins": ALLOWED_ORIGINS}}, allow_headers=["Content-Type", "Authorization"])

_index = None
_chunk_records = []


def get_or_build_index():
    global _index, _chunk_records
    if _index is not None and _chunk_records:
        return _index, _chunk_records

    _chunk_records = load_metadata(METADATA_STORE_PATH)
    _index = load_faiss_index(FAISS_INDEX_PATH)
    if _index is None or not _chunk_records or _index.ntotal != len(_chunk_records):
        pages = load_all_documents(DOCUMENTS_DIR)
        if pages:
            _chunk_records = build_chunk_records(pages)
            _index = upsert_index(_chunk_records, FAISS_INDEX_PATH, METADATA_STORE_PATH)
        else:
            _index, _chunk_records = None, []
    return _index, _chunk_records


def invalidate_index():
    global _index, _chunk_records
    _index, _chunk_records = None, []


def admin_authorized() -> bool:
    configured = ADMIN_API_TOKEN.strip()
    supplied = request.headers.get("Authorization", "")
    if supplied.lower().startswith("bearer "):
        supplied = supplied[7:].strip()
    return len(configured) >= 32 and bool(supplied) and hmac.compare_digest(supplied, configured)


def require_admin():
    if len(ADMIN_API_TOKEN.strip()) < 32:
        return jsonify({"error": "Admin access is disabled. Configure a random ADMIN_API_TOKEN of at least 32 characters."}), 503
    if not admin_authorized():
        return jsonify({"error": "Administrator authentication required."}), 401
    return None


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Upload exceeds the configured request-size limit."}), 413


@app.route("/api/health", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "HRCompassAI",
        "adminConfigured": len(ADMIN_API_TOKEN.strip()) >= 32,
        "storageWritable": DOCUMENTS_DIR.exists() and DOCUMENTS_DIR.is_dir() and os.access(DOCUMENTS_DIR, os.W_OK),
    })


@app.route("/api/roles", methods=["GET"])
def roles():
    return jsonify({
        "roles": list(ROLES.keys()),
        "permissions": {key: value if value is not None else "__all__" for key, value in ROLES.items()},
    })


@app.route("/api/index-status", methods=["GET"])
def index_status():
    try:
        index, chunks = get_or_build_index()
    except Exception:
        app.logger.exception("Policy index initialization failed")
        return jsonify({"error": "Policy index initialization failed. Check server logs and embedding configuration."}), 503
    if index is None:
        return jsonify({"indexed": False, "vectorCount": 0, "documentCount": 0})
    doc_names = sorted({row["source"] for row in chunks})
    return jsonify({
        "indexed": True, "vectorCount": index.ntotal,
        "documentCount": len(doc_names), "documents": doc_names,
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        body = {}
    query = body.get("query") if isinstance(body.get("query"), str) else ""
    query = query.strip()
    role = body.get("role", "Employee")
    if not query:
        return jsonify({"error": "query is required"}), 400
    if len(query) > 4000:
        return jsonify({"error": "query must be 4000 characters or fewer"}), 400
    if not isinstance(role, str) or role not in ROLES:
        return jsonify({"error": "Unknown workspace role"}), 400

    try:
        index, chunk_records = get_or_build_index()
    except Exception:
        app.logger.exception("Policy index initialization failed during chat")
        return jsonify({
            "error": "The policy search service is temporarily unavailable. Please check the server logs."
        }), 503
    if index is None or not chunk_records:
        return jsonify({
            "answer": "No policy documents have been indexed yet. Please ask your HR administrator to upload documents.",
            "sources": [], "confidence": 0.0, "found": False,
        })

    try:
        retrieved = retrieve_chunks(
            query=query, index=index, chunk_records=chunk_records,
            top_k=TOP_K, threshold=SIMILARITY_THRESHOLD,
        )
    except Exception:
        app.logger.exception("Policy retrieval failed")
        return jsonify({
            "error": "Policy search is temporarily unavailable. Please try again shortly."
        }), 503
    if not retrieved:
        return jsonify({
            "answer": "This information is not available in the company policy documents.",
            "sources": [], "confidence": 0.0, "found": False,
        })

    context = build_context(retrieved, max_chars=4000)
    from system_llm import generate_answer
    answer = generate_answer(query, retrieved, context)
    if answer.startswith("Error:"):
        app.logger.error("Configured LLM provider failed: %s", answer)
        return jsonify({
            "answer": "The answer service is temporarily unavailable. Please check the configured LLM provider.",
            "sources": [], "confidence": 0.0, "found": False,
        }), 503
    if "not available in policy" in answer.lower():
        answer = "This information is not available in the company policy documents."

    confidence = float(retrieved[0].get("confidence", retrieved[0]["similarity"]))
    sources = [{"source": source, "page": page} for source, page in extract_unique_sources(retrieved)]
    return jsonify({
        "answer": answer, "sources": sources,
        "confidence": round(confidence, 4), "found": True,
    })


@app.route("/api/admin/session", methods=["POST"])
def admin_session():
    if len(ADMIN_API_TOKEN.strip()) < 32:
        return jsonify({"error": "Admin access is not configured on this server."}), 503
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        body = {}
    token = body.get("token") if isinstance(body.get("token"), str) else ""
    if not token or not hmac.compare_digest(token, ADMIN_API_TOKEN):
        return jsonify({"error": "Invalid administrator token."}), 401
    return jsonify({"authenticated": True})


@app.route("/api/admin/documents", methods=["GET"])
def admin_list_documents():
    denied = require_admin()
    if denied:
        return denied
    docs = sorted(
        (item for item in DOCUMENTS_DIR.iterdir() if item.is_file() and item.suffix.lower() in ALLOWED_EXTENSIONS),
        key=lambda item: item.name.lower(),
    )
    return jsonify({"documents": [
        {"name": item.name, "sizeKB": round(item.stat().st_size / 1024, 1)}
        for item in docs
    ]})


@app.route("/api/admin/upload", methods=["POST"])
def admin_upload():
    denied = require_admin()
    if denied:
        return denied
    if "files" not in request.files:
        return jsonify({"error": "No files part in request"}), 400
    files = [item for item in request.files.getlist("files") if item and item.filename]
    if not files:
        return jsonify({"error": "Choose at least one file to upload."}), 400
    if len(files) > MAX_UPLOAD_FILES:
        return jsonify({"error": f"Upload at most {MAX_UPLOAD_FILES} files at a time."}), 400

    validated = []
    for item in files:
        safe_name = secure_filename(item.filename)
        if not safe_name or Path(safe_name).suffix.lower() not in ALLOWED_EXTENSIONS:
            return jsonify({"error": f"Unsupported or invalid filename: {item.filename}"}), 400
        if (DOCUMENTS_DIR / safe_name).exists():
            return jsonify({"error": f"A document named '{safe_name}' already exists. Delete it first to replace it."}), 409
        payload = item.read(MAX_CONTENT_LENGTH + 1)
        if not payload or len(payload) > MAX_CONTENT_LENGTH:
            return jsonify({"error": f"File '{safe_name}' is empty or exceeds the upload limit."}), 400
        validated.append((safe_name, payload))

    for safe_name, payload in validated:
        (DOCUMENTS_DIR / safe_name).write_bytes(payload)

    FAISS_INDEX_PATH.unlink(missing_ok=True)
    METADATA_STORE_PATH.unlink(missing_ok=True)
    invalidate_index()
    return jsonify({
        "uploaded": [name for name, _ in validated],
        "message": f"{len(validated)} file(s) uploaded. Rebuild the index to apply.",
    }), 201


@app.route("/api/admin/document/<filename>", methods=["DELETE"])
def admin_delete_document(filename: str):
    denied = require_admin()
    if denied:
        return denied
    safe_name = secure_filename(filename)
    if not safe_name or safe_name != filename or Path(safe_name).suffix.lower() not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Invalid document name."}), 400
    target = DOCUMENTS_DIR / safe_name
    if not target.is_file():
        return jsonify({"error": f"File '{safe_name}' not found"}), 404
    target.unlink()
    FAISS_INDEX_PATH.unlink(missing_ok=True)
    METADATA_STORE_PATH.unlink(missing_ok=True)
    invalidate_index()
    return jsonify({"deleted": safe_name})


@app.route("/api/admin/rebuild", methods=["POST"])
def admin_rebuild():
    denied = require_admin()
    if denied:
        return denied
    try:
        pages = load_all_documents(DOCUMENTS_DIR)
        if not pages:
            return jsonify({"error": "No documents found to index"}), 400
        chunks = build_chunk_records(pages)
        index = upsert_index(chunks, FAISS_INDEX_PATH, METADATA_STORE_PATH)
        global _index, _chunk_records
        _index, _chunk_records = index, chunks
        return jsonify({
            "success": True, "chunkCount": len(chunks),
            "vectorCount": index.ntotal,
            "message": f"Index rebuilt with {len(chunks)} chunks from {len(pages)} pages.",
        })
    except Exception:
        app.logger.exception("Index rebuild failed")
        return jsonify({"error": "Index rebuild failed. Check the server logs."}), 500


@app.route("/api/<path:path>")
def unknown_api_route(path):
    return jsonify({"error": "API endpoint not found."}), 404


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    if not FRONTEND_DIST.is_dir():
        return jsonify({"error": "Frontend build not found. Run npm run build in frontend/."}), 404
    requested = FRONTEND_DIST / path
    if path and requested.is_file():
        return send_from_directory(FRONTEND_DIST, path)
    return send_from_directory(FRONTEND_DIST, "index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
