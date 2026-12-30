NAVANEETHGPT v7.0 — QUICK START (English + simple Telugu)

1) ZIP extract chesi navaneethgpt_v7 folder ni VS Code lo open cheyyandi.
2) VS Code terminal lo project root nundi run cheyyandi:

   & "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
   & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

3) Root folder lo .env create cheyyandi:
   Copy-Item .env.example .env
   notepad .env

   GROQ_API_KEY=mee_existing_groq_key
   GROQ_MODEL=openai/gpt-oss-120b
   CORS_ALLOWED_ORIGINS=http://127.0.0.1:5173,http://localhost:5173

4) v6 data preserve cheyyali ante v6 backend ni stop chesi, v6\data\navaneethgpt.db file ni v7\data\ folder ki copy cheyyandi. README.md lo exact PowerShell command undi.

5) Frontend dependencies install:
   cd frontend
   npm install

6) TERMINAL 1 — project root lo FastAPI start:
   & ".\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
   Ee terminal ni running lo unchandi.

7) TERMINAL 2 — frontend folder lo React start:
   cd frontend
   npm run dev

8) Browser lo http://127.0.0.1:5173 open cheyyandi.

Important:
- Groq key backend root .env lone undali. frontend/.env lo pettakandi.
- Backend port 8001, React port 5173.
- Existing v6 project/database ni backup ga unchandi.
