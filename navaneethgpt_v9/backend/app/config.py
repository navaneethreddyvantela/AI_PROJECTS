from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

DATA_DIR = Path(os.getenv("NAVANEETH_DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
if not DATA_DIR.is_absolute():
    DATA_DIR = (PROJECT_ROOT / DATA_DIR).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = Path(os.getenv("NAVANEETH_DB_PATH", str(DATA_DIR / "navaneethgpt.db"))).expanduser()
if not DB_PATH.is_absolute():
    DB_PATH = (PROJECT_ROOT / DB_PATH).resolve()
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "720"))
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8001"))

# RAG files and the local embedded Qdrant database stay inside the project data folder.
QDRANT_LOCAL_PATH = Path(
    os.getenv("QDRANT_LOCAL_PATH", str(DATA_DIR / "qdrant_local"))
).expanduser()
if not QDRANT_LOCAL_PATH.is_absolute():
    QDRANT_LOCAL_PATH = (PROJECT_ROOT / QDRANT_LOCAL_PATH).resolve()
QDRANT_LOCAL_PATH.mkdir(parents=True, exist_ok=True)

RAG_EMBEDDING_MODEL = os.getenv(
    "RAG_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
).strip()
RAG_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1100"))
RAG_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "160"))
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "200"))


def get_signing_secret() -> str:
    """Get an app signing key from the environment or a local generated file.

    For a real deployment, set JWT_SECRET_KEY to a long random value in the
    deployment's secret manager. The local file fallback is for this learning app.
    """
    configured = os.getenv("JWT_SECRET_KEY", "").strip()
    if configured:
        if len(configured) < 32:
            raise RuntimeError("JWT_SECRET_KEY must contain at least 32 characters.")
        return configured

    secret_file = DATA_DIR / "jwt_secret.key"
    if secret_file.exists():
        secret = secret_file.read_text(encoding="utf-8").strip()
        if len(secret) >= 32:
            return secret

    secret = secrets.token_urlsafe(48)
    secret_file.write_text(secret, encoding="utf-8")
    try:
        secret_file.chmod(0o600)
    except OSError:
        pass
    return secret
