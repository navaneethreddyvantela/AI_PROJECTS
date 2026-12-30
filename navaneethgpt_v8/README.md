# NavaneethGPT v8.0 — RAG-powered PDF Document Intelligence

NavaneethGPT v8.0 builds on the working v7 React + FastAPI application. It adds PDF ingestion, page-aware chunking, local vector search with Qdrant, retrieval-grounded answers from Groq, and source/page citations.

## What's new in v8.0

- Upload text-based PDF files (one file per upload; 20 MB and 200-page limits).
- Extract text page by page with `pypdf`.
- Split page text into overlapping chunks (default 1,100 characters with 160-character overlap).
- Generate local vectors and store chunks in persistent embedded Qdrant; no Docker, Qdrant Cloud cluster, or Qdrant API key is needed.
- Ask questions against all your indexed PDFs or a selected subset.
- Retrieve only the signed-in user's document chunks and cite source filename and page number.
- Save RAG questions and answers to the existing SQLite account history.
- Delete a PDF and its indexed vector chunks from the workspace.
- Keep the v7 AI Analyzer, Decoder Lab, Pattern Explorer, login, and History & Export.

## Architecture

```text
React + Vite (port 5173)
        |
        | Bearer token + JSON / multipart upload
        v
FastAPI (port 8001)
        |
        +-- SQLite: accounts, sessions, analyses, document metadata
        |
        +-- PDF parser: pypdf -> page text -> overlapping chunks
        |
        +-- Local embedding engine
        |      +-- Optional FastEmbed multilingual neural model
        |      +-- Built-in feature-hash fallback for Python 3.15 environments
        |
        +-- Qdrant local embedded vector store
        |
        +-- Groq GPT-OSS 120B: grounded answer + citations
```

## Embedding note for your Python version

Your existing computer setup uses CPython 3.15. The main `requirements.txt` therefore installs Qdrant Client without the optional FastEmbed extra. The app remains usable and automatically uses its built-in Unicode-aware feature-hash vectorizer if FastEmbed is unavailable. This fallback is a lexical retrieval baseline, **not a neural semantic embedding model**.

For stronger multilingual semantic retrieval, use a Python version supported by ONNX Runtime (Python 3.14 is the recommended optional environment at the time this project was prepared), then install `requirements-fastembed.txt`. FastEmbed's documented multilingual MiniLM model produces 384-dimensional vectors. See the links in the project handoff for the current compatibility details.

The embedding backend is saved in `data/rag_embedding_backend.txt` so a collection is not silently queried with a different vector space after restarting. If you intentionally switch embedding backends/models, stop FastAPI and delete both `data/qdrant_local/` and `data/rag_embedding_backend.txt`, then upload your PDFs again to rebuild the index. Do not delete these files during normal use.

## Requirements

- Windows 10/11
- Python 3.15 (your current interpreter is supported by the core project dependencies and the plain Qdrant Client; see embedding note above)
- Node.js 20.19+ or 22.12+; your installed Node 24 is suitable
- A working Groq API key in the backend `.env` file
- Internet access for package installation, Groq requests, and (when using FastEmbed) the first embedding-model download

## 1. Extract and open the project

Extract `navaneethgpt_v8.zip` into:

```text
C:\PROJECTS\navaneethgpt_v8
```

Open that exact folder in VS Code. The root should contain `backend`, `frontend`, `tests`, `requirements.txt`, and `.env.example`.

Do not overwrite or delete your working `navaneethgpt_v7` project.

## 2. Create the Python environment and install backend dependencies

Open PowerShell at `C:\PROJECTS\navaneethgpt_v8`:

```powershell
& "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" -m pip check
```

If your Python executable is installed elsewhere, replace the first command with the executable path that works on your PC.

## 3. Copy your v7 configuration, account database, and JWT secret

Stop the v7 FastAPI backend before copying its SQLite file. Keep v7 as a backup. From the v8 project root, run:

```powershell
$Old = "C:\PROJECTS\navaneethgpt_v7"
Copy-Item "$Old\.env" ".\.env" -Force
New-Item -ItemType Directory -Force .\data | Out-Null
Copy-Item "$Old\data\navaneethgpt.db" ".\data\navaneethgpt.db" -Force

if (Test-Path "$Old\data\jwt_secret.key") {
    Copy-Item "$Old\data\jwt_secret.key" ".\data\jwt_secret.key" -Force
}
```

Your existing Groq key stays in the backend root `.env`. Do not put it in `frontend/.env` or any React source file.

If your v7 project or database lives somewhere else, replace `$Old` with the actual path. If you prefer a clean test database, skip the database copy; v8 creates the SQLite tables automatically at startup.

The v8 backend automatically adds the `documents` table to the copied SQLite database. Existing v7 users and analyses are retained.

## 4. Configure the React API URL

From the v8 project root:

```powershell
Copy-Item .\frontend\.env.example .\frontend\.env -Force
```

The file should contain:

```env
VITE_API_BASE_URL=http://127.0.0.1:8001/api/v1
```

Never put `GROQ_API_KEY` in this frontend file.

## 5. Install React packages

Open a second terminal, then run:

```powershell
cd C:\PROJECTS\navaneethgpt_v8\frontend
npm install
```

Your Node/npm versions from v7 can be reused. The v8 package-lock file is generated by `npm install` on your computer.

## 6. Run the application in two terminals

### Terminal 1 — FastAPI backend

From the v8 project root:

```powershell
cd C:\PROJECTS\navaneethgpt_v8
& ".\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

Keep this terminal running. **Do not add `--reload` or multiple workers:** Qdrant's embedded local storage should be opened by one backend process only.

Health check: http://127.0.0.1:8001/api/v1/health  
API docs: http://127.0.0.1:8001/docs

### Terminal 2 — React frontend

```powershell
cd C:\PROJECTS\navaneethgpt_v8\frontend
npm run dev
```

Open: http://127.0.0.1:5173

Keep both terminals running.

## 7. Use the PDF Knowledge Base

1. Sign in with your existing v7 account.
2. Open **PDF Knowledge Base** in the sidebar.
3. Choose a text-based PDF and click **Upload and index PDF**.
4. Wait for extraction, chunking, embedding, and indexing to finish. The first FastEmbed model load can take longer and needs internet access.
5. Select all documents or choose a subset.
6. Ask a question. The app searches the current user's Qdrant chunks, sends only the retrieved excerpts plus the question to Groq, then displays the answer and page citations.
7. Open **History & Export** to see the question and answer saved in your account history.

### PDF limits and known limitations

- PDF only; maximum 20 MB and 200 pages per file.
- The document must contain selectable text. Scanned image-only PDFs are rejected with a clear message; OCR is not included in v8.0.
- Password-protected PDFs are not supported.
- The local project keeps the original PDF under `data/uploads/<user_id>/`, Qdrant vectors under `data/qdrant_local/`, and FastEmbed cache under `data/fastembed_cache/`.
- Embeddings are generated locally. Retrieved PDF excerpts and your question are sent to the configured Groq API to draft the answer. Do not upload documents you are not permitted to send to that provider.
- The answer prompt treats document text as untrusted reference material and asks the model not to follow instructions inside PDFs. Still review AI answers against the cited source pages.

## 8. API endpoints added in v8.0

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/documents` | List the signed-in user's PDFs |
| POST | `/api/v1/documents/upload` | Upload, parse, chunk, embed, and index one PDF (multipart form field `file`) |
| DELETE | `/api/v1/documents/{document_id}` | Delete the user's PDF and its Qdrant points |
| POST | `/api/v1/documents/ask` | Retrieve passages and answer a question |

Example question request:

```json
{
  "question": "What are the main objectives in this report?",
  "document_ids": null,
  "top_k": 6
}
```

`document_ids: null` searches all PDFs belonging to the signed-in user. The API validates selected document IDs and adds a user ID filter to every vector search.

## Optional: Install FastEmbed neural embeddings

The main install deliberately avoids ONNX Runtime so your current Python 3.15 environment can install the project dependencies. If you install Python 3.14 separately, create the venv with that interpreter and install both requirement files:

```powershell
py -3.14 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt -r requirements-fastembed.txt
```

Use this optional setup before uploading PDFs for the first time. If a Qdrant collection was already created with the feature-hash fallback, you must rebuild it before switching to FastEmbed: stop FastAPI, delete `data\qdrant_local` and `data\rag_embedding_backend.txt`, then restart and upload the PDFs again.

## Troubleshooting

- **`python-multipart` missing:** run `& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt` again.
- **Qdrant local storage lock:** ensure only one Uvicorn backend process is using this project's `data\qdrant_local` folder. Stop the old process before restarting.
- **Embedding backend says `feature_hash`:** the app is using the built-in lexical fallback. It works without ONNX Runtime, but it is less semantically capable than FastEmbed.
- **No text extracted:** the PDF may be scanned. Use a text-searchable/OCR-processed PDF; OCR is not part of this release.
- **Groq 401/429/502:** verify the root `.env` key and model, then restart FastAPI. The key must remain backend-only.
- **Frontend cannot reach API:** make sure Terminal 1 is running on port 8001 and `frontend/.env` contains the API URL above.
- **Port 8001 is busy:** inspect with `netstat -ano | findstr ":8001"`; identify a PID's command line before stopping anything.

## Security and deployment boundary

This is a local portfolio/learning application, not a production document management service. It uses account-scoped SQLite metadata and vector filters, but it has not had a formal security audit. Before public deployment, add HTTPS, rate limits, file scanning, stronger tenant isolation controls, background ingestion jobs, backups, monitoring, and a production vector database. Never expose the local development servers directly to the public internet.
