# NavaneethGPT v6.0 — FastAPI Backend + Streamlit Frontend

NavaneethGPT v6.0 separates the application into two services:

- **FastAPI backend**: registration, login, token authentication, Groq requests, pattern analysis, and per-user SQLite history.
- **Streamlit frontend**: the user interface. It calls the backend over HTTP and does not call Groq directly.

## What's new in v6.0

- FastAPI REST API with interactive Swagger documentation at `/docs`.
- Separate Streamlit frontend that communicates with the API.
- JSON registration/login and short-lived signed bearer tokens.
- Server-side session records make logout revoke the current token.
- Existing v5 SQLite `users` and `analyses` tables are retained; a new `api_sessions` table is added automatically.
- Authenticated AI analysis, deterministic pattern analysis, and per-user history endpoints.
- History list, individual delete, clear-all, and JSON/CSV export endpoints.
- Groq API key remains on the backend only, in `.env`.
- API validates input size, username format, and password length.

## Requirements

- Python 3.10 or later. If using a very new Python version, make sure compatible package wheels are available for all requirements.
- A Groq API key for AI analysis. Login, decoder tools, pattern analysis, and history do not need a Groq key.

## 1. Extract and open the project

Extract `navaneethgpt_v6.zip`. Open the `navaneethgpt_v6` folder itself in VS Code. The `requirements.txt` file should be directly inside that folder.

## 2. Create a virtual environment (PowerShell)

Your earlier Windows setup used this Python executable path. Run these commands from the project root:

```powershell
& "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

If that Python path changes on your computer, use the full path to the Python executable that works on your system.

## 3. Configure the backend

```powershell
Copy-Item .env.example .env
notepad .env
```

Set your Groq API key (do not share it):

```env
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

The current Groq model catalogue lists `openai/gpt-oss-120b` as a production model. Model availability and account limits can change; check the [Groq supported models](https://console.groq.com/docs/models) page if the provider returns a model error.

If `JWT_SECRET_KEY` is left blank, the backend creates a random local signing key at `data/jwt_secret.key`. Do not delete or share this file while you want existing sessions to remain valid. For a deployed service, configure a strong secret using your hosting provider's secret manager.

## 4. Optional: migrate your v5 users and history

Stop the v5 app first. If you want to keep your v5 accounts and history, copy the existing database file into the v6 project's `data` folder:

```powershell
New-Item -ItemType Directory -Force .\data | Out-Null
Copy-Item "FULL_PATH_TO_v5\data\navaneethgpt.db" ".\data\navaneethgpt.db"
```

Replace `FULL_PATH_TO_v5` with the real location of your extracted v5 project. Do not copy the database while v5 is actively writing to it. The v6 backend creates the additional `api_sessions` table automatically. If you do not migrate it, v6 creates a new database at first startup.

## 5. Start the FastAPI backend

Open **Terminal 1** in the project root and run:

```powershell
.\run_backend.ps1
```

Or use the direct command:

```powershell
& ".\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open these URLs:

- API health: http://127.0.0.1:8000/api/v1/health
- Interactive API documentation: http://127.0.0.1:8000/docs

Keep Terminal 1 running.

## 6. Start the Streamlit frontend

Open **Terminal 2** in the same project root and run:

```powershell
.\run_frontend.ps1
```

Or use:

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run frontend/app.py
```

The frontend opens at http://localhost:8501. Keep both terminals running while using the app.

## 7. API endpoints

| Method | Endpoint | Auth required | Purpose |
|---|---|---:|---|
| GET | `/api/v1/health` | No | Backend and Groq configuration status |
| POST | `/api/v1/auth/register` | No | Create account |
| POST | `/api/v1/auth/login` | No | Sign in and receive bearer token |
| GET | `/api/v1/auth/me` | Yes | Current account |
| POST | `/api/v1/auth/logout` | Yes | Revoke current session |
| POST | `/api/v1/analyze` | Yes | Groq-powered analysis; saves result |
| POST | `/api/v1/patterns` | Yes | Local pattern report; saves result |
| POST | `/api/v1/history` | Yes | Save a decoder result |
| GET | `/api/v1/history` | Yes | List this user's history |
| GET | `/api/v1/history/export?format=json` | Yes | Export this user's history as JSON or CSV |
| DELETE | `/api/v1/history/{id}` | Yes | Delete one of this user's records |
| DELETE | `/api/v1/history` | Yes | Delete all of this user's records |

## 8. Test the API in Swagger

1. Open http://127.0.0.1:8000/docs.
2. Expand `POST /api/v1/auth/register` and create a test account.
3. Expand `POST /api/v1/auth/login` and sign in.
4. Copy the `access_token` from the response.
5. Click **Authorize** near the top of Swagger and paste the token as the bearer credential.
6. Try `GET /api/v1/auth/me`, `POST /api/v1/patterns`, and `GET /api/v1/history`.
7. AI analysis additionally requires a valid Groq key in the backend `.env` file.

## Folder structure

```text
navaneethgpt_v6/
├── backend/
│   └── app/
│       ├── main.py          # API routes and auth dependencies
│       ├── config.py        # environment settings and signing key
│       ├── database.py      # SQLite operations
│       ├── security.py      # password hashing and signed tokens
│       ├── schemas.py       # request/response validation
│       └── analyzer.py      # local analysis and Groq service
├── frontend/
│   └── app.py               # Streamlit frontend calling the API
├── tests/
│   └── test_security.py
├── data/                    # created/used locally; do not commit
├── .env.example
├── requirements.txt
├── run_backend.ps1
├── run_frontend.ps1
└── README.md
```

## Troubleshooting

- **`Error loading ASGI app`**: Make sure the terminal's current folder is the project root (the folder containing `backend`, `frontend`, and `requirements.txt`).
- **`File does not exist: frontend/app.py`**: Check that you extracted the full ZIP and opened the outer `navaneethgpt_v6` folder.
- **Frontend cannot reach backend**: Start Terminal 1 first and check `http://127.0.0.1:8000/api/v1/health`.
- **401 Unauthorized**: Sign in again. Tokens expire after the configured number of minutes and logout revokes the current token.
- **Groq key missing**: Put `GROQ_API_KEY` in the root `.env` file; restart the backend after changing it.
- **Groq HTTP 404**: Check `GROQ_MODEL` against the provider's current supported model catalogue and your account access.
- **Port already in use**: Stop the existing backend/frontend process or change the port in the run command and update `API_BASE_URL` accordingly.

## Security notes and deployment boundary

This is a local learning/portfolio build, not a production-ready identity platform. It uses PBKDF2 password hashing, signed expiring bearer tokens, server-side session revocation, parameterized SQLite statements, and per-user history filters. Before exposing it publicly, add HTTPS, a managed secret store, rate limiting and login throttling, email verification/password reset, stronger monitoring, database backups, and a production database. Never expose the local development server directly to the public internet.
