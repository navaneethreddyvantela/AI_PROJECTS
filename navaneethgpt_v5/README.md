# NavaneethGPT v5.0 — Accounts + Permanent History

NavaneethGPT v5.0 builds on v4.0 and adds local user accounts and permanent per-user analysis history using SQLite.

## What's new in v5.0

- Sign-up and sign-in using a username and password.
- Passwords stored as salted PBKDF2-HMAC-SHA256 hashes, never as plain text.
- Each account sees only its own analysis history.
- AI analysis, deterministic decoder results, and pattern reports are saved to SQLite.
- History persists after closing and reopening Streamlit.
- Download the signed-in user's history as JSON or CSV.
- Confirm-before-delete control for deleting the signed-in user's history.
- Groq API keys remain in `.env` or session input and are not stored in SQLite.
- Preserves v4.0 AI analyzer, Base64/hex/URL/ROT13/QWERTY tools, Caesar explorer, and pattern explorer.

## Important security scope

This is a local learning/portfolio application, not a production authentication service. The SQLite database is stored on the same computer in `data/navaneethgpt.db`. Anyone with direct access to that file or the computer can access or modify local data. There is no email verification, password reset, multi-factor authentication, remote account service, or production-grade rate limiting. Use a unique password and do not expose the Streamlit server to the public internet without adding proper production security.

## 1. Extract and open the project

Extract `navaneethgpt_v5.zip` and open the `navaneethgpt_v5` folder in VS Code. The `app.py` and `requirements.txt` files should be directly inside the folder.

## 2. Create a virtual environment (PowerShell)

If the Python launcher `py` works:

```powershell
py -m venv .venv
```

If `python` is not recognized but your Python install is at the path used in previous setup steps:

```powershell
& "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
```

## 3. Install dependencies

```powershell
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

## 4. Configure Groq (optional for local tools)

Local decoders, pattern checks, login, database storage, and history work without a Groq key.

For AI analysis, copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
notepad .env
```

Add your key:

```env
GROQ_API_KEY=your_actual_groq_api_key
```

Create/manage keys at https://console.groq.com/keys. Never share your key or upload `.env` to GitHub. The `.gitignore` excludes it.

## 5. Run the app

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
```

The app creates the `data` directory and `navaneethgpt.db` automatically on first launch.

## 6. First use

1. Open the app in your browser.
2. Select **Create account** and choose a username and password (at least 8 characters).
3. Sign in.
4. Use AI Analyzer, Decoder Lab, or Pattern Explorer.
5. Open **History & Export** to view permanent saved records and download JSON/CSV.
6. Sign out and sign back in to verify that your history remains.

## Folder structure

```text
navaneethgpt_v5/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── data/                  # created automatically at runtime
    └── navaneethgpt.db    # local SQLite database; do not upload publicly
```

## Troubleshooting

- **`File does not exist: app.py`**: In PowerShell run `Get-Location` and `Get-ChildItem`. Use `cd` to enter the extracted project folder.
- **`GROQ_API_KEY is missing`**: Confirm `.env` is beside `app.py` and is named `.env`, not `.env.txt`.
- **HTTP 401**: Check the Groq key.
- **HTTP 404**: Select a currently available model from the app sidebar and confirm it is available to your Groq account.
- **HTTP 429**: Check Groq usage/rate limits and retry later.
- **Forgot a local password**: This learning version has no password-reset flow. The database owner can remove the local account data directly, but doing so also removes its saved analysis history.

## Data ownership

All accounts and history are stored in one local SQLite file. Queries for analysis history are filtered by the signed-in user's numeric ID. The Groq API key is not written into this database.
