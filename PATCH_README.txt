NAVANEETHGPT v9.0 — CITATION REPAIR PATCH

Purpose:
Fix cases where the Groq draft omits or invents [S#] citation markers, causing
source validation to reject otherwise supported answers.

Files:
- backend/app/agentic_rag.py : patched backend module
- test_citation_repair.py   : focused regression test

Apply on Windows:
1. Stop the v9 FastAPI backend with Ctrl+C. Leave the React/Vite terminal running.
2. From C:\PROJECTS\navaneethgpt_v9, back up the current file:
   Copy-Item .\backend\app\agentic_rag.py .\backend\app\agentic_rag.py.bak -Force
3. Extract this ZIP into C:\PROJECTS\navaneethgpt_v9 and allow the file to be overwritten.
4. Restart FastAPI with the FlashRank environment:
   & ".\.venv-flashrank\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
5. Keep the frontend running at http://127.0.0.1:5173 and repeat the same PDF question.

What changed:
- The answer prompt explicitly lists allowed source markers.
- If the model omits or mistypes citations, the backend attempts a conservative
  lexical match between each answer line and retrieved source excerpts.
- The existing Groq source-entailment verifier still runs before an answer is
  marked verified_supported. Citation repair alone does NOT approve a claim.

Notes:
- This patch does not change Qdrant data, SQLite, .env, or the FlashRank cache.
- Your dashboard's feature_hash embedding engine remains a lexical fallback;
  install/configure FastEmbed separately if you want neural dense embeddings.
