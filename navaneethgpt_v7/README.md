# NavaneethGPT v7.0 — React + FastAPI

NavaneethGPT v7.0 replaces the Streamlit interface from v6.0 with a responsive React application. The FastAPI backend, account system, Groq analysis, decoder/pattern APIs, and SQLite data model remain compatible with v6.0.

## What's new in v7.0

- React + Vite frontend with a responsive dark workspace.
- Sign-in and registration screens connected to the existing FastAPI auth endpoints.
- AI Analyzer using the authenticated `/api/v1/analyze` endpoint.
- Decoder Lab for Base64, hexadecimal, URL, ROT13, QWERTY-neighbour transformations, and Caesar shifts.
- Pattern Explorer using the backend's deterministic pattern endpoint.
- Account-scoped History with individual delete, clear-all, CSV export, and JSON export.
- Bearer token stored in browser `sessionStorage` (cleared when the browser session ends or you sign out).
- Existing v6 backend routes and SQLite tables retained. CORS always includes local Vite origins on port 5173.

## Requirements

- Python 3.10 or later
- Node.js 20.19+ or 22.12+ recommended for the Vite 6 toolchain
- A Groq API key for AI analysis (decoder, patterns, accounts, and history do not require Groq)

## 1. Extract the project

Extract `navaneethgpt_v7.zip`, then open the extracted `navaneethgpt_v7` folder in VS Code. The project root must contain `backend`, `frontend`, `requirements.txt`, and `.env.example`.

## 2. Create the Python environment

From PowerShell in the project root:

```powershell
& "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

If your Python executable is installed elsewhere, replace the first command's path with the Python executable that works on your PC.

## 3. Configure the backend `.env`

Create the file. Since your v6 project already has a working Groq key, the easiest approach is to copy its local `.env` file into v7 (this command copies the file locally; it does not upload or display the key):

```powershell
Copy-Item "C:\Users\navan\Downloads\navaneethgpt_v6\navaneethgpt_v6\.env" ".\.env"
notepad .env
```

If that v6 `.env` path is unavailable, create a new file instead:

```powershell
Copy-Item .env.example .env
notepad .env
```

Make sure your root `.env` contains the existing Groq key and model:

```env
GROQ_API_KEY=your_existing_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
JWT_SECRET_KEY=
ACCESS_TOKEN_MINUTES=720
CORS_ALLOWED_ORIGINS=http://127.0.0.1:5173,http://localhost:5173
API_HOST=127.0.0.1
API_PORT=8001
```

Do not put the Groq key in any frontend file. It belongs only in the backend `.env` file and must never be committed or shared.

**If you copy your v6 `.env` instead of creating a new one:** keep the existing `GROQ_API_KEY`, `GROQ_MODEL`, and (if configured) `JWT_SECRET_KEY`, but update `CORS_ALLOWED_ORIGINS` to include `http://127.0.0.1:5173,http://localhost:5173`. The v7 backend also adds those two local Vite origins automatically.

## 4. Preserve your v6 accounts and history (recommended)

Stop the v6 backend before copying the database. The v6 project location used in the previous setup was:

`C:\Users\navan\Downloads\navaneethgpt_v6\navaneethgpt_v6`

After extracting v7, open PowerShell in the v7 project root and run:

```powershell
New-Item -ItemType Directory -Force .\data | Out-Null
Copy-Item "C:\Users\navan\Downloads\navaneethgpt_v6\navaneethgpt_v6\data\navaneethgpt.db" ".\data\navaneethgpt.db"
```

If the file exists, also copy the local JWT signing key so existing v6 session tokens remain verifiable:

```powershell
if (Test-Path "C:\Users\navan\Downloads\navaneethgpt_v6\navaneethgpt_v6\data\jwt_secret.key") {
    Copy-Item "C:\Users\navan\Downloads\navaneethgpt_v6\navaneethgpt_v6\data\jwt_secret.key" ".\data\jwt_secret.key"
}
```

If your database is in a different location, use that exact path. Keep the original v6 project and database as a backup. If you do not copy the database, v7 will create a new empty database on first startup.

## 5. Install the React dependencies

Open a second terminal (or use a terminal after Python setup) and run:

```powershell
cd frontend
npm install
```

Create `frontend/.env` (optional; the default is already port 8001):

```env
VITE_API_BASE_URL=http://127.0.0.1:8001/api/v1
```

Vite exposes only variables prefixed with `VITE_` to the browser. Never put `GROQ_API_KEY` in this file.

## 6. Run the application — two terminals

### Terminal 1: FastAPI backend

From the v7 project root:

```powershell
& ".\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

Or run `.
un_backend.ps1`.

Check the backend:

- Health: http://127.0.0.1:8001/api/v1/health
- Swagger: http://127.0.0.1:8001/docs

Keep this terminal running.

### Terminal 2: React frontend

From the v7 project root:

```powershell
cd frontend
npm run dev
```

Or from the project root run `.
un_frontend.ps1` after `npm install`.

Open: http://127.0.0.1:5173

Keep both terminals running while using the application.

## 7. Main API endpoints reused from v6

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Backend health and Groq status |
| POST | `/api/v1/auth/register` | Create account |
| POST | `/api/v1/auth/login` | Sign in |
| GET | `/api/v1/auth/me` | Validate session |
| POST | `/api/v1/auth/logout` | Revoke session |
| POST | `/api/v1/analyze` | Groq-powered analysis (auto-saves result) |
| POST | `/api/v1/patterns` | Deterministic pattern report (auto-saves result) |
| POST | `/api/v1/history` | Save a decoder result |
| GET | `/api/v1/history` | List current user's history |
| DELETE | `/api/v1/history/{id}` | Delete one record |
| DELETE | `/api/v1/history` | Clear current user's history |
| GET | `/api/v1/history/export?format=csv` | Export CSV |
| GET | `/api/v1/history/export?format=json` | Export JSON |

## Troubleshooting

- **`npm` is not recognized:** install Node.js LTS, close and reopen VS Code, then run `node --version` and `npm --version`.
- **Vite cannot connect to FastAPI:** check that Terminal 1 is running and that `frontend/.env` points to `http://127.0.0.1:8001/api/v1`.
- **CORS error in the browser:** ensure the root `.env` includes the Vite origins. Restart FastAPI after changing `.env` because CORS is read when the backend starts.
- **Port 8001 is already in use:** inspect it using `netstat -ano | findstr ":8001"`. Do not terminate a PID until you identify its command line. Alternatively, choose a free backend port and update both `API_PORT` and `VITE_API_BASE_URL`.
- **401 Unauthorized:** sign in again. Tokens expire and logout revokes the active session.
- **Groq not configured:** verify `GROQ_API_KEY` in the v7 root `.env`, then restart FastAPI. The key must not be in `frontend/.env`.
- **Groq 401:** verify the key at the Groq console. Do not paste it into chat or source code.

## Security and deployment boundary

This is a local learning/portfolio project, not a production identity platform. It reuses the v6 backend's password hashing, signed expiring bearer tokens, server-side session revocation, parameterized SQLite operations, and account-scoped history. Before public deployment, add HTTPS, a managed secret store, rate limiting/login throttling, recovery and verification flows, monitoring, backups, and a production database. Do not expose the local development server directly to the public internet.
