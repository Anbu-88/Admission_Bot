# Admission Chatbot (Render-ready, no Ollama dependency)

This project is configured for cloud deployment with open-source models on Hugging Face Inference.

## What changed

- Removed Ollama dependency from runtime code.
- LLM calls now use `huggingface_hub.InferenceClient`.
- Embeddings now use open-source `sentence-transformers` models.
- Added production controls:
  - configurable CORS
  - optional trusted hosts
  - optional admin-key protection for `/api/ingest` and `/api/reset`
  - safer reset path handling
  - dynamic `PORT` and `WEB_CONCURRENCY`
- Added Render blueprint: `render.yaml`.
- Added repo hygiene:
  - `.gitignore`
  - stricter `.dockerignore`

## Model choice

Set `LLM_MODEL` to a conversational model supported by your Hugging Face provider routing.

Example:

```env
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
HF_PROVIDER=auto
```

If you need an exact custom checkpoint, host it behind a TGI/vLLM endpoint and set:

```env
LLM_BASE_URL=https://your-endpoint-url
```

When `LLM_BASE_URL` is set, it is used instead of `LLM_MODEL`.

## Environment variables

Use `.env.example` as the template.

Core variables:

- `LLM_PROVIDER=huggingface`
- `LLM_MODEL=Qwen/Qwen2.5-7B-Instruct`
- `HF_API_TOKEN=...` (recommended for production)
- `HF_PROVIDER=auto`
- `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`
- `CHROMA_PERSIST_DIR=./chroma_db` (local)
- `DOCUMENTS_DIR=./documents` (local)

Production/security:

- `CORS_ALLOW_ORIGINS=*`
- `ALLOWED_HOSTS=your-backend.onrender.com`
- `PROTECT_ADMIN_ENDPOINTS=true`
- `ADMIN_API_KEY=your-strong-secret`

## Render deployment

### 1) Deploy with `render.yaml`

This repo includes a `render.yaml` that configures:

- Docker web service
- health check at `/api/health`
- persistent disk mounted at `/var/data`
- default data paths:
  - `/var/data/chroma_db`
  - `/var/data/documents`

### 2) Set secrets in Render dashboard

At minimum:

- `HF_API_TOKEN`
- `ADMIN_API_KEY` (if `PROTECT_ADMIN_ENDPOINTS=true`)

### 3) Upload documents to persistent disk path

Place `.docx` files in `/var/data/documents`.

On startup, the app auto-indexes new documents.

## Local run

### Docker

```powershell
Copy-Item .env.example .env
docker compose up --build
```

By default, Docker maps the app to `http://localhost:8001`.  
Set `HOST_PORT` in `.env` if you need a different host port.

### Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## API

- `GET /api/health`
- `GET /api/documents`
- `POST /api/chat`
- `POST /api/ingest` (admin-key protected if enabled)
- `DELETE /api/reset` (admin-key protected if enabled)

If admin protection is enabled, send:

```http
X-Admin-Key: <ADMIN_API_KEY>
```

## Notes

- `chroma_db/` is runtime data and should not be committed.
- Keep admission `.docx` files on persistent storage in production.
- The app only answers from indexed document context.
