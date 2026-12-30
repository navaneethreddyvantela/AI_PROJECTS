# NavaneethGPT v4.0

A Streamlit keyboard-text analyzer with local decoder tools and optional Groq-powered AI analysis.

## Features

- Groq AI analysis with selectable model IDs.
- Local Base64, hexadecimal, URL, ROT13, and QWERTY-neighbour transformations.
- Caesar cipher explorer (all 25 shifts).
- Keyboard-pattern metrics, repeated-character detection, and keyboard-row distribution.
- Session history with JSON and CSV export.
- Optional Groq connection test.

> Important: arbitrary random characters cannot be reliably translated without a known encoding, cipher, keyboard mapping, or labelled training examples. Playful interpretations are explicitly fictional.

## 1. Open the project

Extract the ZIP and open the `navaneethgpt_v4` folder in VS Code. Make sure `app.py` and `requirements.txt` are directly inside the folder you opened.

## 2. Create and activate a virtual environment (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If `py` is not available, use your installed Python executable. For example:

```powershell
& "$env:LOCALAPPDATA\Python\pythoncore-3.15-64\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

If the `python` command is not recognized, use:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

## 4. Add your Groq API key

Copy `.env.example` to `.env` in the same folder as `app.py`, then edit `.env`:

```env
GROQ_API_KEY=your_real_groq_api_key
```

Create a key in the Groq Console: https://console.groq.com/keys

Never upload `.env` to GitHub or share your API key. `.env` is intentionally not included in the ZIP.

## 5. Run the application

```powershell
python -m streamlit run app.py
```

If `python` is not recognized:

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
```

## Model selection

The default is `openai/gpt-oss-120b`. You can change the model in the app sidebar. Model availability can depend on the current Groq catalogue and your account access. Check https://console.groq.com/docs/models.

## Troubleshooting

- **`File does not exist: app.py`**: In the terminal, run `Get-Location` and `Get-ChildItem`. Use `cd` to move into the extracted `navaneethgpt_v4` folder before running Streamlit.
- **`GROQ_API_KEY is missing`**: Confirm `.env` is beside `app.py` and is named `.env`, not `.env.txt`.
- **HTTP 401**: Check that your Groq key is valid.
- **HTTP 404 / model not found**: Open the model selector and choose a model currently listed for your Groq account.
- **HTTP 429**: Check your Groq rate limits and retry later.

Local decoder and pattern tools work without a Groq API key. Only the AI Analyzer and connection test need the key.
