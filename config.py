"""Centralized, environment-driven configuration for HRCompassAI."""
import os
import shutil
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data"
DATA_DIR = Path(os.getenv("HR_DATA_DIR", str(DEFAULT_DATA_DIR))).expanduser().resolve()
DOCUMENTS_DIR = DATA_DIR / "documents"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

# Seed a newly mounted data directory once. Never silently restore files later.
if os.getenv("HR_DATA_DIR") and DATA_DIR != DEFAULT_DATA_DIR:
    seed_marker = DATA_DIR / ".hrcompass-seeded"
    if not seed_marker.exists():
        seed_documents = DEFAULT_DATA_DIR / "documents"
        seed_vectors = DEFAULT_DATA_DIR / "vector_store"
        if not any(DOCUMENTS_DIR.iterdir()) and seed_documents.is_dir():
            for source in seed_documents.iterdir():
                if source.is_file():
                    shutil.copy2(source, DOCUMENTS_DIR / source.name)
            if seed_vectors.is_dir():
                for source in seed_vectors.iterdir():
                    if source.is_file():
                        shutil.copy2(source, VECTOR_STORE_DIR / source.name)
        seed_marker.write_text("initialized\\n", encoding="utf-8")

# Use hosted embeddings on small Render instances instead of importing PyTorch.
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "5"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
DISTANCE_THRESHOLD = float(os.getenv("DISTANCE_THRESHOLD", "2.0"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3")
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))
OLLAMA_RETRIES = int(os.getenv("OLLAMA_RETRIES", "2"))

ADMIN_API_TOKEN = os.getenv("ADMIN_API_TOKEN", "").strip()
MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", str(16 * 1024 * 1024)))
ALLOWED_ORIGINS = [
    origin.strip() for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
    ).split(",") if origin.strip()
]

ROLES = {
    "Employee": ["General", "Leave", "Code of Conduct", "Benefits"],
    "HR": None,
}

FAISS_INDEX_PATH = VECTOR_STORE_DIR / "hr_faiss.index"
METADATA_STORE_PATH = VECTOR_STORE_DIR / "hr_metadata.json"
EMBEDDING_MARKER_PATH = VECTOR_STORE_DIR / "embedding_config.json"
