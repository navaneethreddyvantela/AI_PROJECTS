from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import uuid
import time
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from . import database
from .analyzer import analyze_patterns, call_groq
from .config import DATA_DIR, GROQ_API_KEY, GROQ_MODEL, MAX_PDF_MB
from . import rag_service
from . import agentic_rag, research, ocr
from .schemas import (
    AnalysisResponse,
    AskDocumentsRequest,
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


UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_PDF_BYTES = MAX_PDF_MB * 1024 * 1024

app = FastAPI(
    title="NavaneethGPT API",
    version="10.0.0",
    description=(
        "FastAPI backend for NavaneethGPT. It handles user accounts, bearer-token authentication, "
        "Groq-powered analysis, per-user SQLite history, PDF ingestion, local Qdrant retrieval, LangGraph agentic RAG, hybrid dense/BM25 search, optional FlashRank reranking, and source validation."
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
    return {"name": "NavaneethGPT API", "version": "10.0.0", "docs": "/docs"}


@app.get("/api/v1/health", tags=["System"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "navaneethgpt-api",
        "version": "10.0.0",
        "groq_configured": bool(GROQ_API_KEY),
        "model": GROQ_MODEL,
        "rag_enabled": True,
        "vector_store": "qdrant-local",
        "embedding_backend": rag_service.embedding_backend_name(),
        **agentic_rag.capabilities(),
        "ocr_available": ocr.ocr_available(),
        "ocr_enabled": ocr.OCR_ENABLED,
        "research_modes": ["qa", "compare", "summary"],
    }


@app.get("/api/v1/documents", tags=["PDF Knowledge Base"])
def list_documents(current_user: CurrentUser) -> list[dict[str, Any]]:
    return database.get_user_documents(current_user["id"])


@app.post("/api/v1/documents/upload", status_code=201, tags=["PDF Knowledge Base"])
async def upload_document(
    current_user: CurrentUser,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    raw_name = (file.filename or "uploaded.pdf").replace("\\", "/").split("/")[-1]
    safe_name = re.sub(r"[^A-Za-z0-9._() -]", "_", raw_name).strip(" .")[:180]
    if not safe_name or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Upload a PDF file with a .pdf extension.")
    content = await file.read(MAX_PDF_BYTES + 1)
    await file.close()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail=f"PDF exceeds the {MAX_PDF_MB} MB upload limit.")
    if not content.lstrip().startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail="The uploaded file does not have a valid PDF header.")

    document_id = str(uuid.uuid4())
    user_folder = UPLOAD_DIR / str(current_user["id"])
    user_folder.mkdir(parents=True, exist_ok=True)
    storage_name = f"{document_id}.pdf"
    destination = user_folder / storage_name
    relative_storage_path = str(Path("uploads") / str(current_user["id"]) / storage_name)

    try:
        page_count, chunk_count = rag_service.process_pdf(
            current_user["id"], document_id, safe_name, content
        )
        destination.write_bytes(content)
        result = database.create_document(
            document_id=document_id,
            user_id=current_user["id"],
            file_name=safe_name,
            storage_path=relative_storage_path,
            file_size=len(content),
            page_count=page_count,
            chunk_count=chunk_count,
        )
        return result
    except ValueError as exc:
        try:
            rag_service.delete_document_vectors(current_user["id"], document_id)
        except Exception:
            pass
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        try:
            rag_service.delete_document_vectors(current_user["id"], document_id)
        except Exception:
            pass
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        try:
            rag_service.delete_document_vectors(current_user["id"], document_id)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail="PDF processing failed. Check the backend terminal for details.") from exc
    finally:
        if not database.get_user_document(current_user["id"], document_id):
            destination.unlink(missing_ok=True)


@app.delete("/api/v1/documents/{document_id}", response_model=MessageResponse, tags=["PDF Knowledge Base"])
def remove_document(document_id: str, current_user: CurrentUser) -> MessageResponse:
    document = database.get_user_document(current_user["id"], document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found in your workspace.")
    try:
        rag_service.delete_document_vectors(current_user["id"], document_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Could not remove this document from the vector index.") from exc
    removed = database.delete_document(current_user["id"], document_id)
    if removed:
        file_path = (DATA_DIR / removed["storage_path"]).resolve()
        uploads_root = UPLOAD_DIR.resolve()
        if file_path.is_relative_to(uploads_root):
            file_path.unlink(missing_ok=True)
    return MessageResponse(message="Document and its indexed chunks were deleted.")


@app.get("/api/v1/documents/evaluation", tags=["Research"])
def evaluation(current_user: CurrentUser) -> dict[str, Any]:
    return database.rag_evaluation(current_user["id"])


@app.get("/api/v1/documents/{document_id}/file", tags=["PDF Knowledge Base"])
def open_document(document_id: str, current_user: CurrentUser):
    document = database.get_user_document(current_user["id"], document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found in your workspace.")
    file_path = (DATA_DIR / document["storage_path"]).resolve()
    owner_root = (UPLOAD_DIR / str(current_user["id"])).resolve()
    if not file_path.is_relative_to(owner_root) or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Original PDF is unavailable.")
    return FileResponse(file_path, media_type="application/pdf", filename=document["file_name"],
                        content_disposition_type="inline", headers={"Cache-Control": "private, no-store"})


@app.post("/api/v1/documents/ask", tags=["PDF Knowledge Base"])
def ask_documents(payload: AskDocumentsRequest, current_user: CurrentUser) -> dict[str, Any]:
    started = time.monotonic()
    uid = current_user["id"]
    documents = database.get_user_documents(uid)
    if not documents:
        raise HTTPException(status_code=400, detail="Upload a PDF before asking a document question.")
    owned_ids = {item["id"] for item in documents}
    selected_ids = list(dict.fromkeys(payload.document_ids)) if payload.document_ids is not None else [row["id"] for row in documents]
    if not selected_ids:
        raise HTTPException(status_code=400, detail="Select at least one PDF.")
    if not set(selected_ids).issubset(owned_ids):
        raise HTTPException(status_code=404, detail="One or more selected documents were not found in your workspace.")
    if payload.mode == "compare" and not 2 <= len(selected_ids) <= 5:
        raise HTTPException(status_code=400, detail="Select 2–5 PDFs for comparison.")
    if payload.mode == "summary" and len(selected_ids) > 5:
        raise HTTPException(status_code=400, detail="Select 1–5 PDFs for a sampled summary.")
    scope = database.document_scope(selected_ids)
    conversation_id = payload.conversation_id or str(uuid.uuid4())
    turns = database.recent_verified_turns(uid, conversation_id, scope) if payload.mode == "qa" and payload.conversation_id else []
    resolved, memory_detail = research.resolve_followup(payload.question, turns)
    try:
        result = research.research_answer(uid, resolved, selected_ids, payload.mode, payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        message = str(exc)
        code = 429 if "rate limit" in message.lower() else 502 if "groq" in message.lower() else 503
        raise HTTPException(status_code=code, detail=message) from exc
    if turns:
        result["workflow"] = [{"step": "Conversation context", "status": "completed", "detail": memory_detail}] + result.get("workflow", [])
    result.update({"resolved_question": resolved, "conversation_id": conversation_id, "mode": payload.mode})
    saved_text = result["answer"]
    if result.get("sources"):
        saved_text += "\n\nSources:\n" + "\n".join(
            f"- {item['reference']} {item['file_name']}, page {item['page_number']}"
            for item in result["sources"]
        )
    saved = database.save_analysis(uid, "RAG document question", payload.question, saved_text)
    elapsed = int((time.monotonic() - started) * 1000)
    match = research.expected_match(payload.expected_answer, result)
    database.save_rag_run(uid, saved["id"], conversation_id, scope, payload.mode, payload.question,
                          resolved, result, elapsed, payload.expected_answer, match)
    return {**result, "history_id": saved["id"], "latency_ms": elapsed, "expected_match": match}


@app.post("/api/v1/documents/ask/stream", tags=["Research"])
async def stream_documents(payload: AskDocumentsRequest, current_user: CurrentUser) -> StreamingResponse:
    """Stream progress, then verified answer text only after the entire validation finishes."""
    def event(kind: str, **values: Any) -> str:
        return json.dumps({"type": kind, **values}, ensure_ascii=False) + "\n"

    async def stream():
        yield event("progress", message="Retrieving evidence and checking citations…")
        task = asyncio.create_task(asyncio.to_thread(ask_documents, payload, current_user))
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=3)
                if not task.done():
                    yield event("progress", message="Research and source validation in progress…")
            result = task.result()
            if result.get("grounding_status") == "verified_supported":
                for start in range(0, len(result["answer"]), 80):
                    yield event("answer_delta", text=result["answer"][start:start + 80])
                    await asyncio.sleep(0.015)
            yield event("result", result=result)
        except HTTPException as exc:
            yield event("error", message=str(exc.detail), status=exc.status_code)
        except Exception:
            yield event("error", message="Document research failed. Check the backend terminal.", status=500)
        finally:
            # A disconnected client may leave a running worker; consume its eventual exception.
            if not task.done():
                task.add_done_callback(lambda finished: finished.exception() if not finished.cancelled() else None)

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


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
