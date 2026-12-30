from __future__ import annotations

import csv
import io
import json
import os
import re
from contextlib import asynccontextmanager
from typing import Any, Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from . import database
from .analyzer import analyze_patterns, call_groq
from .config import GROQ_API_KEY, GROQ_MODEL
from .schemas import (
    AnalysisResponse,
    AnalyzeRequest,
    HistoryCreateRequest,
    LoginRequest,
    MessageResponse,
    PatternResponse,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from .security import create_access_token, decode_access_token, hash_password, verify_password


@asynccontextmanager
async def lifespan(_: FastAPI):
    database.init_database()
    yield


app = FastAPI(
    title="NavaneethGPT API",
    version="7.0.0",
    description=(
        "FastAPI backend for NavaneethGPT. It handles user accounts, bearer-token authentication, "
        "Groq-powered analysis, pattern reports, and per-user SQLite history."
    ),
    lifespan=lifespan,
)

configured_origins = {
    item.strip()
    for item in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")
    if item.strip()
}
# Always allow the local Vite development origins. This also protects users who
# carry forward a v6 .env file that still lists the old Streamlit port 8501.
configured_origins.update({"http://127.0.0.1:5173", "http://localhost:5173"})
allowed_origins = sorted(configured_origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> dict[str, Any]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to access this endpoint.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_access_token(credentials.credentials)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session is invalid or expired. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    session = database.get_active_session(payload["jti"], payload["sub"])
    user = database.get_public_user(payload["sub"])
    if session is None or user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session is no longer active. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"id": user["id"], "username": user["username"], "jti": payload["jti"]}


CurrentUser = Annotated[dict[str, Any], Depends(get_current_user)]


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    return {"name": "NavaneethGPT API", "version": "7.0.0", "docs": "/docs"}


@app.get("/api/v1/health", tags=["System"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "navaneethgpt-api",
        "version": "7.0.0",
        "groq_configured": bool(GROQ_API_KEY),
        "model": GROQ_MODEL,
    }


@app.post("/api/v1/auth/register", response_model=MessageResponse, status_code=201, tags=["Authentication"])
def register(payload: RegisterRequest) -> MessageResponse:
    salt_hex, password_hash = hash_password(payload.password)
    try:
        database.create_user(payload.username, salt_hex, password_hash)
    except Exception as exc:
        # The unique username index is the final authority in concurrent sign-ups.
        if "UNIQUE constraint failed" in str(exc):
            raise HTTPException(status_code=409, detail="That username is already registered.") from exc
        raise
    return MessageResponse(message="Account created. You can now sign in.")


@app.post("/api/v1/auth/login", response_model=TokenResponse, tags=["Authentication"])
def login(payload: LoginRequest) -> TokenResponse:
    user = database.get_user_by_username(payload.username.strip())
    if not user or not verify_password(payload.password, user["password_salt"], user["password_hash"]):
        raise HTTPException(
            status_code=401,
            detail="Username or password is incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token, _jti, expires_at = create_access_token(int(user["id"]))
    public_user = UserResponse(
        id=int(user["id"]), username=str(user["username"]), created_at=str(user["created_at"])
    )
    return TokenResponse(access_token=token, expires_at=expires_at, user=public_user)


@app.get("/api/v1/auth/me", response_model=UserResponse, tags=["Authentication"])
def me(current_user: CurrentUser) -> UserResponse:
    user = database.get_public_user(current_user["id"])
    if user is None:
        raise HTTPException(status_code=404, detail="User account was not found.")
    return UserResponse(**user)


@app.post("/api/v1/auth/logout", response_model=MessageResponse, tags=["Authentication"])
def logout(current_user: CurrentUser) -> MessageResponse:
    database.revoke_session(current_user["jti"])
    return MessageResponse(message="Signed out successfully.")


@app.post("/api/v1/analyze", response_model=AnalysisResponse, tags=["AI Analysis"])
def analyze(payload: AnalyzeRequest, current_user: CurrentUser) -> dict[str, Any]:
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Groq is not configured. Add GROQ_API_KEY to the project .env file and restart the backend.",
        )
    try:
        result = call_groq(payload.input_text, payload.playful_guess, GROQ_API_KEY, GROQ_MODEL)
    except RuntimeError as exc:
        message = str(exc)
        code = 429 if "rate limit" in message.lower() else 502
        raise HTTPException(status_code=code, detail=message) from exc
    return database.save_analysis(current_user["id"], "AI analysis", payload.input_text, result)


@app.post("/api/v1/patterns", response_model=PatternResponse, tags=["Analysis Tools"])
def patterns(payload: AnalyzeRequest, current_user: CurrentUser) -> PatternResponse:
    report = analyze_patterns(payload.input_text)
    saved = database.save_analysis(
        current_user["id"],
        "Pattern analysis",
        payload.input_text,
        json.dumps(report, ensure_ascii=False, indent=2),
    )
    return PatternResponse(report=report, saved_analysis=AnalysisResponse(**saved))


@app.post("/api/v1/history", response_model=AnalysisResponse, status_code=201, tags=["History"])
def create_history(payload: HistoryCreateRequest, current_user: CurrentUser) -> dict[str, Any]:
    return database.save_analysis(
        current_user["id"], payload.analysis_type, payload.input_text, payload.result_text
    )


@app.get("/api/v1/history", response_model=list[AnalysisResponse], tags=["History"])
def list_history(
    current_user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> list[dict[str, Any]]:
    return database.get_user_history(current_user["id"], limit)


@app.delete("/api/v1/history", response_model=MessageResponse, tags=["History"])
def clear_history(current_user: CurrentUser) -> MessageResponse:
    deleted = database.delete_user_history(current_user["id"])
    return MessageResponse(message=f"Deleted {deleted} saved analyses.")


@app.delete("/api/v1/history/{analysis_id}", response_model=MessageResponse, tags=["History"])
def remove_history_item(analysis_id: int, current_user: CurrentUser) -> MessageResponse:
    deleted = database.delete_analysis(current_user["id"], analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis not found in your history.")
    return MessageResponse(message="Analysis deleted.")


@app.get("/api/v1/history/export", tags=["History"])
def export_history(
    current_user: CurrentUser,
    format: str = Query(default="json", pattern="^(json|csv)$"),
) -> Response:
    rows = database.get_user_history(current_user["id"], 200)
    if format == "json":
        content = json.dumps(rows, ensure_ascii=False, indent=2)
        return Response(content, media_type="application/json", headers={"Content-Disposition": "attachment; filename=navaneethgpt_history.json"})
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["id", "created_at", "analysis_type", "input_text", "result_text"],
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        output.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=navaneethgpt_history.csv"},
    )
