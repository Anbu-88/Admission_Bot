# Takshashila University Admission Chatbot

A FastAPI and LangChain based admission assistant for Takshashila University. The chatbot reads `.docx` admission documents, extracts paragraph and table content, stores searchable embeddings in ChromaDB, and answers questions through an Ollama language model with source excerpts.

The app is built for questions about admissions, courses, fees, registration, transport, hostel details, and other information present in the uploaded Word documents.

## Main Features

- Browser chat UI served from `frontend/index.html`
- FastAPI backend with health, document, ingestion, reset, and chat APIs
- Automatic `.docx` ingestion on startup
- Manual ingestion endpoint for newly added documents
- Word table parsing with header-aware row formatting
- ChromaDB vector store persisted in `chroma_db/`
- Ollama embeddings using `nomic-embed-text`
- Ollama chat model using `gemma4:e2b`
- Hybrid retrieval: semantic vector search plus lexical reranking
- Source excerpts shown in the chat response
- Docker Compose setup with mounted `documents/` and `chroma_db/`

## Technology Stack

| Layer | Component | Purpose |
| --- | --- | --- |
| Frontend | HTML, CSS, JavaScript | Chat interface, quick questions, source display |
| API | FastAPI, Uvicorn | HTTP routes and static frontend serving |
| Configuration | pydantic-settings | Loads `.env` and environment variables |
| Document parsing | python-docx | Extracts Word paragraphs and tables |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | Splits document text into retrievable chunks |
| Embeddings | LangChain Ollama embeddings | Converts chunks and questions into vectors |
| Vector DB | ChromaDB via `langchain-chroma` | Stores and searches embedded chunks |
| Retrieval | Custom hybrid logic in `rag.py` | Combines semantic search with exact keyword scoring |
| LLM | ChatOllama | Generates final answers from retrieved context |
| Runtime | Docker, Docker Compose | Containerized backend and frontend |

## Architecture

```text
User Browser
    |
    | HTTP
    v
FastAPI app (main.py)
    |
    | /api/chat
    v
RAG pipeline (rag.py)
    |
    | retrieves relevant chunks
    v
ChromaDB vector store (vector_store.py, chroma_db/)
    ^
    |
Document loader (document_loader.py)
    ^
    |
.docx files in documents/

Ollama is used for both:
- embeddings: nomic-embed-text
- answer generation: gemma4:e2b
```

## Request Flow

1. User asks a question in the browser UI.
2. `frontend/index.html` sends a `POST /api/chat` request.
3. `main.py` validates and sanitizes the question.
4. `rag.py` expands common terms, for example `CSC` can match `CSE`.
5. ChromaDB returns semantic candidates from embedded document chunks.
6. `rag.py` also scores chunks lexically for exact matches like `B.Tech`, `CSE`, `annual fee`, and `total fees`.
7. The top chunks are formatted with source names and passed to the Ollama chat model.
8. The API returns the answer, source excerpts, original question, and model name.
9. The UI displays the answer and expandable sources.

## Document Ingestion Flow

1. Put Word documents in `documents/`.
2. On startup, `main.py` calls `_ingest_new_docs()`.
3. `document_loader.py` scans for `.docx` files.
4. Paragraphs are extracted in document order.
5. Tables are converted into searchable lines:

   ```text
   Programme: B.Tech CSE (Data Science); Annual Fee (Rs): 2,00,000; Total Fees (Rs): 2,15,000
   ```

6. Text is split into chunks using `CHUNK_SIZE` and `CHUNK_OVERLAP`.
7. `vector_store.py` embeds the chunks and stores them in ChromaDB.
8. Already indexed files are skipped based on their `source` metadata.

## Project Structure

```text
admission_bot/
|-- README.md
|-- .env.example
|-- .env                         # local runtime settings, not committed
|-- .dockerignore
|-- Dockerfile
|-- docker-compose.yml
|-- requirements.txt
|-- config.py                    # application settings
|-- main.py                      # FastAPI app, routes, startup ingestion
|-- rag.py                       # query expansion, retrieval, reranking, LLM call
|-- vector_store.py              # ChromaDB creation, cache, metadata, document insert
|-- document_loader.py           # Word parsing, table extraction, chunk creation
|-- frontend/
|   `-- index.html               # complete browser chat UI
|-- documents/
|   |-- application_and_registration_fee.docx
|   |-- fees_structure.docx
|   |-- industry_integrated_fees_structure.docx
|   |-- Takshashila_University_Brochure.docx
|   |-- Transport_fees_structure.docx
|   `-- TU_Transport_Fees_2026_27.docx
`-- chroma_db/                   # Chroma vector database, generated at runtime
```

## Component Details

### `main.py`

Responsible for the web server and API layer.

- Creates the FastAPI app.
- Serves the frontend at `/`.
- Mounts static files from `frontend/`.
- Runs startup ingestion.
- Provides `/api/health`, `/api/documents`, `/api/ingest`, `/api/chat`, and `/api/reset`.
- Sanitizes chat questions by removing HTML tags and repeated whitespace.
- Clears Chroma cache before deleting the vector store on reset.

### `document_loader.py`

Responsible for reading Word documents.

- Uses `python-docx`.
- Reads paragraphs and tables in document order.
- Converts table headers and rows into self-contained text.
- Removes duplicate merged table cells.
- Splits content into LangChain documents.
- Adds `source` metadata with the filename.

This is important for fee documents because table rows must stay understandable after chunking and embedding.

### `vector_store.py`

Responsible for ChromaDB and embeddings.

- Uses `OllamaEmbeddings` by default.
- Supports optional HuggingFace multilingual embeddings.
- Creates or loads the `admission_docs` Chroma collection.
- Stores metadata for:
  - embedding model
  - index schema version
- Reindexes automatically when the embedding model or schema version changes.
- Caches the Chroma store to avoid repeated initialization.
- Provides `add_documents()`, `get_store()`, `get_retriever()`, and `clear_cache()`.

### `rag.py`

Responsible for retrieval and answer generation.

- Expands user queries with common equivalents.
- Treats `CSC` as a likely reference to `CSE` when the context contains CSE.
- Retrieves semantic candidates from ChromaDB.
- Adds lexical scoring for exact programme and fee terms.
- Deduplicates retrieved chunks.
- Formats context with source names.
- Sends the final context and question to ChatOllama.
- Returns answer text and source excerpts.

### `frontend/index.html`

Responsible for the user experience.

- Sidebar with university branding and quick questions.
- Chat message area.
- Text input with Enter-to-send behavior.
- Calls `/api/chat`.
- Shows bot answers and expandable source excerpts.
- Displays errors if the API request fails.

### `config.py`

Responsible for runtime settings.

- Uses `pydantic-settings`.
- Reads `.env` automatically.
- Provides defaults for model names, paths, chunking, retrieval count, retry count, and timeout.

### Docker Files

`Dockerfile`:

- Uses `python:3.11-slim`.
- Installs Python dependencies.
- Copies the app into `/app`.
- Creates runtime folders.
- Runs Uvicorn on port `8000`.

`docker-compose.yml`:

- Builds the app image.
- Exposes `8000:8000`.
- Loads `.env`.
- Mounts:
  - `./documents:/app/documents`
  - `./chroma_db:/app/chroma_db`
- Restarts unless stopped.

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Chat UI |
| `GET` | `/api/health` | App status, model names, document folder, chunk count |
| `GET` | `/api/documents` | Lists `.docx` files and index status |
| `POST` | `/api/ingest` | Indexes new `.docx` files |
| `POST` | `/api/chat` | Answers a question using RAG |
| `DELETE` | `/api/reset` | Deletes the vector store so documents can be reindexed |

Interactive API docs are available at:

```text
http://localhost:8000/docs
```

## Configuration

Copy `.env.example` to `.env` and edit values as needed.

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `gemma4:e2b` | Chat model used for answers |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model used for Chroma indexing |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB persistence directory |
| `DOCUMENTS_DIR` | `./documents` | Folder containing `.docx` source files |
| `CHUNK_SIZE` | `500` | Maximum chunk size |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `TOP_K` | `4` | Final number of chunks sent to the LLM |
| `USE_MULTILINGUAL_EMBEDDINGS` | `False` | Use HuggingFace multilingual embeddings instead of Ollama |
| `MULTILINGUAL_EMBED_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | HuggingFace multilingual embedding model |
| `MAX_RETRIES` | `3` | LLM retry attempts |
| `TIMEOUT` | `30` | General timeout setting |

For Docker on Windows, if Ollama runs on the host machine, use one of these values depending on your setup:

```env
OLLAMA_BASE_URL=http://host.docker.internal:11434
```

or a reachable LAN/host IP:

```env
OLLAMA_BASE_URL=http://<your-host-ip>:11434
```

## Prerequisites

- Python 3.11 for local development
- Docker and Docker Compose for container deployment
- Ollama running with the required models

Pull the models:

```powershell
ollama pull gemma4:e2b
ollama pull nomic-embed-text
```

## Run With Docker

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Open:

```text
http://localhost:8000
```

Run in the background:

```powershell
docker compose up -d --build
```

View logs:

```powershell
docker logs -f admission_bot
```

Stop:

```powershell
docker compose down
```

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open:

```text
http://localhost:8000
```

## Common Commands

Health check:

```powershell
Invoke-RestMethod http://localhost:8000/api/health
```

List documents:

```powershell
Invoke-RestMethod http://localhost:8000/api/documents
```

Ask a question:

```powershell
Invoke-RestMethod `
  -Uri http://localhost:8000/api/chat `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"question":"What are the B.Tech CSE fees?"}'
```

Ingest new documents:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/api/ingest -Method Post
```

Reset and reindex:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/api/reset -Method Delete
Invoke-RestMethod -Uri http://localhost:8000/api/ingest -Method Post
```

## Adding Or Updating Word Documents

1. Add or replace `.docx` files in `documents/`.
2. If the file is new, call `/api/ingest`.
3. If an existing file changed, call `/api/reset` and then `/api/ingest`, or restart the container so the index is rebuilt.

Recommended document format:

- Use real Word tables for fee structures.
- Keep programme names and fees in the same row.
- Use clear headers such as `Programme`, `Annual Fee`, `TU Term Fee`, and `Total Fees`.
- Prefer `B.Tech CSE` over alternate spellings where possible.

## Response Format

`POST /api/chat` returns:

```json
{
  "question": "What are the B.Tech CSE fees?",
  "answer": "The fees for B.Tech CSE programs are ...",
  "sources": [
    {
      "source": "Transport_fees_structure.docx",
      "excerpt": "Programme: B.Tech CSE (Data Science); Annual Fee..."
    }
  ],
  "model": "gemma4:e2b"
}
```

## Troubleshooting

### Chat says the document has no information

Check that the exact document is indexed:

```powershell
Invoke-RestMethod http://localhost:8000/api/documents
```

If the document changed after indexing, reset and reingest:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/api/reset -Method Delete
Invoke-RestMethod -Uri http://localhost:8000/api/ingest -Method Post
```

### Docker cannot reach Ollama

Update `.env`:

```env
OLLAMA_BASE_URL=http://host.docker.internal:11434
```

If that does not work, use the host machine IP address.

### `attempt to write a readonly database`

This usually means ChromaDB cannot write to `chroma_db/` or the database was left in a bad state. Stop the app, remove or reset the vector store, then rebuild/restart.

```powershell
docker compose down
Remove-Item -Recurse -Force .\chroma_db
New-Item -ItemType Directory .\chroma_db
docker compose up -d --build
```

### Port 8000 is already in use

Find and stop the process using port `8000`, or change the published port in `docker-compose.yml`.

```powershell
Get-NetTCPConnection -LocalPort 8000
```

### Chroma telemetry warnings

Warnings like this are not fatal:

```text
Failed to send telemetry event ... capture() takes 1 positional argument but 3 were given
```

The chatbot can still run and answer questions.

## Notes

- `chroma_db/` is generated runtime data and can be rebuilt from `documents/`.
- `.env` contains local runtime configuration and should not be committed.
- The app only answers from the retrieved document context. If information is not in the documents or not retrieved, the prompt instructs the model to say it does not have that information.
