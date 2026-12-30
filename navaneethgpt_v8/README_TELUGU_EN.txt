NAVANEETHGPT v8.0 — QUICK GUIDE (Simple English + Telugu)

ఈ version లో PDF upload చేసి, PDF లో ఉన్న information గురించి questions అడగవచ్చు.

1) v8 ZIP extract చేసి C:\PROJECTS\navaneethgpt_v8 లో open చేయండి.
2) Project root PowerShell లో Python environment create చేసి dependencies install చేయండి:

   & "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
   & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

3) v7 లోని .env, data\navaneethgpt.db, data\jwt_secret.key files ను v8 కి copy చేయండి.
   README.md లో exact PowerShell commands ఉన్నాయి.
4) frontend folder లోకి వెళ్లి npm install run చేయండి.
5) Terminal 1 లో FastAPI start చేయండి (project root నుండి):

   & ".\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001

6) Terminal 2 లో React start చేయండి:

   cd frontend
   npm run dev

7) Browser లో http://127.0.0.1:5173 open చేయండి.
8) Login -> PDF Knowledge Base -> PDF upload -> Ask a question.

IMPORTANT:
- Qdrant local mode ఉపయోగిస్తున్నాం. Qdrant Cloud account లేదా Docker అవసరం లేదు.
- FastAPI ని ఒక process మాత్రమే run చేయండి. --reload లేదా multiple workers వాడకండి.
- Python 3.15 లో ONNX Runtime wheels అందుబాటులో లేకపోవచ్చు. అందుకే default install local feature-hash fallback వాడుతుంది. ఇది semantic neural embedding కాదు.
- Better multilingual semantic embeddings కోసం Python 3.14 + requirements-fastembed.txt optional setup చూడండి.
- Scanned/image-only PDFs కి OCR లేదు. Selectable text ఉన్న PDF కావాలి.
- PDF chunks + question మాత్రమే Groq కి answer తయారీ కోసం పంపబడతాయి. Sensitive documents upload చేయకండి.
- Groq API key backend root .env లో మాత్రమే ఉండాలి; frontend .env లో కాదు.
