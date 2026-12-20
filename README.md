# HRCompassAI — Employee Policy Retrieval Assistant

HRCompassAI is a React + Flask retrieval-augmented assistant for answering questions from uploaded HR policy documents. It retains the existing FAISS vector search, Sentence Transformers embeddings, PDF/DOCX/TXT ingestion, chat interface, and HR document-management workflow.

## Architecture

- **Frontend:** React 19, Vite, React Router
- **API:** Python 3.11, Flask, Flask-CORS, Gunicorn
- **Retrieval:** deterministic offline feature-hashing vectors + FAISS (no model download or API billing required)
- **Document parsing:** pdfplumber, python-docx, TXT
- **Answer generation:** policy-grounded extractive mode by default; optional Ollama or OpenAI providers
- **Storage:** local `data/` by default; configure `HR_DATA_DIR` to a persistent disk path in production

## Local development

### 1. Configure Python

Use Python 3.11 and create a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

Copy `.env.example` to `.env`. Choose an answer provider:

- **Free/offline default:** keep `EMBEDDING_PROVIDER=local_hash` and `LLM_PROVIDER=extractive`. No OpenAI key, paid API credits, model download, or Ollama server is required. The extractive answerer selects relevant sentences from retrieved policy text; it is less conversational than a generative model but stays within the supplied policy context.
- **Optional Ollama:** set `LLM_PROVIDER=ollama`, start a reachable Ollama server, and pull the configured model.
- **Optional OpenAI:** set `EMBEDDING_PROVIDER=openai`, `LLM_PROVIDER=openai`, and configure `OPENAI_API_KEY` only if you choose to use paid APIs.

Set `ADMIN_API_TOKEN` to a random secret with at least 32 characters. Without it, document-management endpoints remain disabled. Never commit `.env` or expose the admin token in a `VITE_*` variable.

### 3. Start the backend

```bash
python app.py
```

The API runs at `http://localhost:5000`.

### 4. Start the frontend

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Vite runs at `http://localhost:5173` and proxies `/api` to Flask.

### 5. Use HRCompassAI

1. Open the frontend.
2. Open the HR workspace and enter the server-side admin token to unlock document management.
3. Upload PDF, DOCX, or TXT policy documents.
4. Rebuild the vector index.
5. Ask policy questions in the chat.

## Production deployment on Render

A `render.yaml` Blueprint is included. It builds the React app and serves the compiled frontend and Flask API from one web service. It also provisions a persistent disk for uploaded documents, the FAISS index, metadata, and the embedding-model cache.

1. Push this branch and create a Render Blueprint from the repository, or configure a Python web service using the commands in `render.yaml`.
2. The Blueprint defaults to offline feature hashing and extractive answers; no OpenAI secret is required. It generates `ADMIN_API_TOKEN`; retrieve it from the service environment to sign in to the HR admin workspace.
3. Deploy and verify `/health` and `/api/health`.
4. Upload the company's policy files and rebuild the index after the first deployment.

The included Blueprint uses offline providers by default. To opt into a paid OpenAI provider, explicitly change the provider environment variables and add a valid API key. To use Ollama, set `LLM_PROVIDER=ollama`, set `OLLAMA_BASE_URL` to a reachable endpoint, and configure the matching model.

**Persistent storage note:** Render persistent disks require a paid service plan. Do not remove the disk or change `HR_DATA_DIR` after uploading real policy documents unless you have backed up the data. The default repository-local `data/` directory is suitable for local development only; ephemeral deployment filesystems can be lost on restart/redeploy.

## Security and operational notes

- Every `/api/admin/*` operation requires a bearer token checked on the server using constant-time comparison. A UI role selection does not grant admin privileges.
- Admin access is disabled unless a 32-character-or-longer `ADMIN_API_TOKEN` is configured.
- Uploads are limited by request size, file count, extension, sanitized filename, and overwrite checks. Only PDF, DOCX, and TXT files are accepted.
- Keep secrets in the hosting provider's environment settings. Never place secrets in frontend build variables.
- `/health` is a lightweight process health check. It does not make a paid LLM request or load the embedding model.
- The Employee/HR selector remains a client-side workspace selector in this version. It is not a per-document authorization system; do not upload confidential documents requiring employee-specific access until server-side identity and document-level authorization are implemented.

## Configuration

See `.env.example` for supported settings, including `HR_DATA_DIR`, `CORS_ORIGINS`, upload limits, LLM provider/model, and admin token.

## Tests

```bash
pip install -r requirements.txt
python -m pytest -q
cd frontend
npm ci
npm run build
```
