# NavaneethGPT v10.0 — Advanced Document Intelligence

A separate Windows-friendly upgrade of the verified v9.1 RAG application. The
structured citation renderer, bounded two-correction loop and strict verifier
are unchanged. Original keyboard-text analysis, pattern/decoder lab, account
authentication, history and CSV/JSON export, uploads, local Qdrant, hybrid
retrieval, LangGraph and FlashRank remain available.

## Installation on Windows (recommended)

1. Stop **both** v9 terminals (Ctrl+C, or VS Code Kill All Terminals), especially
   the Uvicorn backend before copying a SQLite database or Qdrant index.
2. Extract navaneethgpt_v10.zip into C:\PROJECTS. The resulting folder is
   C:\PROJECTS\navaneethgpt_v10. Do not extract over v9.
3. Open that folder in VS Code and a new PowerShell terminal. Run:

       cd C:\PROJECTS\navaneethgpt_v10
       Set-ExecutionPolicy -Scope Process RemoteSigned
       .\setup_v10.ps1 -MigrateV9

   The setup creates a separate .venv using the working v9 FlashRank Python
   interpreter if present, installs v10 dependencies, runs offline regression
   tests, and builds the React frontend. It copies the standard v9 data folder
   only if v10/data is empty; it never modifies v9. Existing accounts, history,
   PDFs, Qdrant index and embedding marker are copied. Existing Groq settings
   are copied privately into a separate .env if available. If you want a clean
   v10 database, omit -MigrateV9. If setup was interrupted after migration,
   rerun without -MigrateV9. Custom storage paths are not migrated automatically.
   Python 3.12 and Node/npm are recommended. Internet access is needed for package
   installation and Groq. If .env has no key, edit GROQ_API_KEY yourself; never
   paste it into chat. Use -PythonExe "C:\path\to\python.exe" if necessary.

4. **Terminal 1:** start backend and leave it running:

       & ".\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001

5. **Terminal 2:** start frontend:

       cd C:\PROJECTS\navaneethgpt_v10\frontend
       npm.cmd run dev -- --strictPort

   Open http://127.0.0.1:5173 and sign in with your copied account (or register
   a new one for a clean install). Reuse the same two ports only when v9 is
   stopped. To return to v9, stop v10, open the v9 folder and run its original
   commands. The separate browser token keys avoid reusing v9 login state.

## Research modes

- Q&A: original verified v9.1 pipeline. Follow-ups use up to 3 prior verified
  turns in the same conversation, account and selected-document scope to resolve
  the question, never as factual evidence. New Conversation starts another
  conversation; the session restarts on page reload. Every answer retrieves
  fresh evidence.
- Compare PDFs: select 2–5 PDFs; separate hybrid retrieval + FlashRank per PDF
  with an evenly allocated evidence budget (maximum 10 selected passages).
  Comparison is evidence-bounded; a missing fact is not inferred.
- Summarize: select 1–5 PDFs; sample indexed chunks evenly across each PDF.
  A summary of sampled evidence is not a comprehensive full-document synthesis.
- Inline citations and source-card Open page buttons fetch PDFs with the
  current user's bearer token and open the original PDF at its cited page
  using the browser's PDF viewer (page-fragment support depends on the viewer).
- Streaming: the API sends progress events while researching; the validated
  answer is emitted in small chunks only AFTER the verifier returns supported.
  Rejected drafts are never streamed. This is not live unverified model-token
  streaming. Slow runs can still hit timeouts.
- Evaluation: per-account recorded runs, verification/refusal counts, time,
  correction attempts, and optional expected-text matches. Enter a reference
  string in Optional answer benchmark before asking a test question; the
  expected string is not passed to Groq. Matching uses normalized token
  containment on verified answers, not a general semantic accuracy score.

## Optional local scanned PDF OCR

Run in Terminal 1 while backend stopped:

    & ".\.venv\Scripts\python.exe" -m pip install -r requirements-ocr.txt

Install the Tesseract OCR desktop executable separately and add the language
data you need. Set OCR_ENABLED=1 and optionally TESSERACT_CMD to the full
executable path in .env (default Windows path or PATH is discovered).
For example TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe.
Restart the backend. OCR runs locally on pages with little/no selectable text;
maximum 20 OCR pages per PDF by default, 35-second Tesseract timeout per page.
It is not perfect and may misread text/numbers. Re-upload scans to index them
with OCR enabled; previously indexed PDFs are not changed automatically.
When OCR is disabled, scanned-only PDFs are rejected and image-only pages in
mixed PDFs may be skipped. Password-protected PDFs remain unsupported.

## Optional neural embeddings

    & ".\.venv\Scripts\python.exe" -m pip install -r requirements-fastembed.txt

For an empty index, RAG_EMBEDDING_BACKEND=auto tries FastEmbed then lexical
feature hashing; RAG_EMBEDDING_BACKEND=fastembed requires the neural model.
The first upload may need to download the model. Feature-hash and neural
vectors are never mixed. If you copied an existing lexical index, it keeps
using feature_hash; for neural search, start with a separate clean v10 install
and re-upload originals after enabling FastEmbed. Do not erase an existing
index or marker merely to change the model.

## Tests

    & ".\.venv\Scripts\python.exe" -m unittest discover -s tests -p "test_citation_retry.py" -v
    & ".\.venv\Scripts\python.exe" -m unittest discover -s tests -p "test_v10.py" -v

Optional original pytest suite:

    & ".\.venv\Scripts\python.exe" -m pip install -r requirements-dev.txt
    & ".\.venv\Scripts\python.exe" -m pytest -q

Live test: ask “What is the SparkStart Robotics course fee?” on the sample
PDF from v9. Expected INR 4,800, supported by the excerpt on page 3 or page 4.
Then ask "When is it due?" and check the resolved question and citations.
Enter INR 4800 as an optional expected-answer benchmark for the fee question.
The missing-information case should withhold unsupported claims.

## Build verification

Offline unit/API tests (mocked Groq and vector retrieval), core citation
regressions, and an actual Linux Tesseract scanned-page smoke test. Frontend
source was reviewed, and two Node stream-parser tests passed, but package installation/build could not
run in the packaging sandbox because npm packages were unavailable offline.
Windows installation, live Groq, LangGraph runtime (not installed in sandbox),
FastEmbed, Qdrant and FlashRank inference must be verified on the target PC.
This is a local development project, not a hardened production deployment.
Only retrieved excerpts and questions (and limited prior turns for follow-up
resolution) are sent to the hosted Groq API. API keys and indexed data aren't
included in the ZIP.
