NAVANEETHGPT v9.0 — TELUGU + ENGLISH QUICK GUIDE

V9.0 lo Agentic RAG add chesam. Flow: Query Planning -> Dense + BM25 Hybrid Retrieval -> RRF Fusion -> optional FlashRank Reranking -> Groq Answer -> Source Validation.

IMPORTANT: v8 project ni disturb cheyyakandi. v9 ki separate folder use cheyyandi: C:\PROJECTS\navaneethgpt_v9

1) Project root lo PowerShell open chesi: 
& "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

2) v8 backend stop cheyyandi. Full v8 data folder copy cheyyandi (database + uploads + qdrant_local + embedding marker).
$Old = "C:\PROJECTS\navaneethgpt_v8"
Copy-Item "$Old\.env" ".\.env" -Force
New-Item -ItemType Directory -Force .\data | Out-Null
Copy-Item "$Old\data\*" ".\data\" -Recurse -Force

3) Frontend dependencies: 
cd frontend
Copy-Item .env.example .env -Force
npm install
npm run build

4) Terminal 1 (project root):
cd C:\PROJECTS\navaneethgpt_v9
& ".\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001

5) Terminal 2:
cd C:\PROJECTS\navaneethgpt_v9\frontend
npm run dev

Browser: http://127.0.0.1:5173
Health: http://127.0.0.1:8001/api/v1/health
Swagger: http://127.0.0.1:8001/docs

FlashRank optional. Default v9 uses RRF fallback if FlashRank is not installed. Install it with requirements-reranker.txt only if your Python / ONNX Runtime combo is supported.

Never share your .env or API key. Do not run v8 and v9 against the same data directory at the same time.
