from __future__ import annotations

import sqlite3
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from .config import DB_PATH


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def db_connection() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=20)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 20000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_database() -> None:
    """Create the v5-compatible tables plus revocable API sessions."""
    with db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                analysis_type TEXT NOT NULL,
                input_text TEXT NOT NULL,
                result_text TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_user_id_id "
            "ON analyses(user_id, id DESC)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_sessions (
                jti TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_api_sessions_user_id "
            "ON api_sessions(user_id)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                file_name TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_user_id_created "
            "ON documents(user_id, created_at DESC)"
        )

        conn.execute("""
            CREATE TABLE IF NOT EXISTS rag_runs (
                history_id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                conversation_id TEXT NOT NULL,
                scope TEXT NOT NULL,
                mode TEXT NOT NULL,
                question TEXT NOT NULL,
                resolved_question TEXT NOT NULL,
                answer TEXT NOT NULL,
                status TEXT NOT NULL,
                retrieved_count INTEGER NOT NULL,
                corrections INTEGER NOT NULL,
                latency_ms INTEGER NOT NULL,
                expected_answer TEXT,
                expected_match INTEGER,
                created_at TEXT NOT NULL,
                FOREIGN KEY (history_id) REFERENCES analyses(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rag_runs_scope ON rag_runs(user_id, conversation_id, scope, history_id DESC)")


def create_user(username: str, salt_hex: str, password_hash: str) -> int:
    with db_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO users (username, password_salt, password_hash, created_at) "
            "VALUES (?, ?, ?, ?)",
            (username, salt_hex, password_hash, utc_now()),
        )
        return int(cursor.lastrowid)


def get_user_by_username(username: str) -> dict[str, Any] | None:
    with db_connection() as conn:
        row = conn.execute(
            "SELECT id, username, password_salt, password_hash, created_at "
            "FROM users WHERE username = ? COLLATE NOCASE",
            (username,),
        ).fetchone()
    return dict(row) if row else None


def get_public_user(user_id: int) -> dict[str, Any] | None:
    with db_connection() as conn:
        row = conn.execute(
            "SELECT id, username, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def create_session(jti: str, user_id: int, expires_at: str) -> None:
    with db_connection() as conn:
        conn.execute(
            "INSERT INTO api_sessions (jti, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (jti, user_id, utc_now(), expires_at),
        )


def get_active_session(jti: str, user_id: int) -> dict[str, Any] | None:
    with db_connection() as conn:
        row = conn.execute(
            "SELECT jti, user_id, expires_at, revoked_at FROM api_sessions "
            "WHERE jti = ? AND user_id = ? AND revoked_at IS NULL",
            (jti, user_id),
        ).fetchone()
    return dict(row) if row else None


def revoke_session(jti: str) -> None:
    with db_connection() as conn:
        conn.execute(
            "UPDATE api_sessions SET revoked_at = ? WHERE jti = ? AND revoked_at IS NULL",
            (utc_now(), jti),
        )


def save_analysis(user_id: int, kind: str, input_text: str, result_text: str) -> dict[str, Any]:
    with db_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO analyses (user_id, created_at, analysis_type, input_text, result_text) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, utc_now(), kind, input_text, result_text),
        )
        row = conn.execute(
            "SELECT id, user_id, created_at, analysis_type, input_text, result_text "
            "FROM analyses WHERE id = ? AND user_id = ?",
            (int(cursor.lastrowid), user_id),
        ).fetchone()
    return dict(row)


def get_user_history(user_id: int, limit: int = 100) -> list[dict[str, Any]]:
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT id, user_id, created_at, analysis_type, input_text, result_text "
            "FROM analyses WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def delete_user_history(user_id: int) -> int:
    with db_connection() as conn:
        cursor = conn.execute("DELETE FROM analyses WHERE user_id = ?", (user_id,))
        return int(cursor.rowcount)


def delete_analysis(user_id: int, analysis_id: int) -> bool:
    with db_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM analyses WHERE id = ? AND user_id = ?",
            (analysis_id, user_id),
        )
        return cursor.rowcount > 0



def create_document(
    document_id: str,
    user_id: int,
    file_name: str,
    storage_path: str,
    file_size: int,
    page_count: int,
    chunk_count: int,
) -> dict[str, Any]:
    with db_connection() as conn:
        conn.execute(
            "INSERT INTO documents "
            "(id, user_id, file_name, storage_path, file_size, page_count, chunk_count, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (document_id, user_id, file_name, storage_path, file_size, page_count, chunk_count, utc_now()),
        )
        row = conn.execute(
            "SELECT id, user_id, file_name, file_size, page_count, chunk_count, created_at "
            "FROM documents WHERE id = ? AND user_id = ?",
            (document_id, user_id),
        ).fetchone()
    return dict(row)


def get_user_document(user_id: int, document_id: str) -> dict[str, Any] | None:
    with db_connection() as conn:
        row = conn.execute(
            "SELECT id, user_id, file_name, storage_path, file_size, page_count, chunk_count, created_at "
            "FROM documents WHERE id = ? AND user_id = ?",
            (document_id, user_id),
        ).fetchone()
    return dict(row) if row else None


def get_user_documents(user_id: int) -> list[dict[str, Any]]:
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT id, user_id, file_name, file_size, page_count, chunk_count, created_at "
            "FROM documents WHERE user_id = ? ORDER BY created_at DESC",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def delete_document(user_id: int, document_id: str) -> dict[str, Any] | None:
    with db_connection() as conn:
        row = conn.execute(
            "SELECT id, user_id, storage_path FROM documents WHERE id = ? AND user_id = ?",
            (document_id, user_id),
        ).fetchone()
        if row is None:
            return None
        conn.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (document_id, user_id))
    return dict(row)

def document_scope(document_ids: list[str]) -> str:
    return json.dumps(sorted(set(document_ids)), separators=(",", ":"))


def recent_verified_turns(user_id: int, conversation_id: str, scope: str, limit: int = 3) -> list[dict[str, Any]]:
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT question, resolved_question, answer FROM rag_runs WHERE user_id=? AND conversation_id=? "
            "AND scope=? AND status='verified_supported' AND mode='qa' ORDER BY history_id DESC LIMIT ?",
            (user_id, conversation_id, scope, limit),
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


def save_rag_run(user_id: int, history_id: int, conversation_id: str, scope: str, mode: str,
                 question: str, resolved_question: str, result: dict[str, Any],
                 latency_ms: int, expected_answer: str | None, expected_match: bool | None) -> None:
    with db_connection() as conn:
        conn.execute(
            "INSERT INTO rag_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (history_id, user_id, conversation_id, scope, mode, question, resolved_question,
             result.get("answer", ""), result.get("grounding_status", "unknown"),
             result.get("retrieved_count", 0), result.get("metrics", {}).get("citation_corrections", 0),
             latency_ms, expected_answer, None if expected_match is None else int(expected_match), utc_now()),
        )


def rag_evaluation(user_id: int) -> dict[str, Any]:
    with db_connection() as conn:
        stats = conn.execute("""
            SELECT COUNT(*) AS total,
              COALESCE(SUM(CASE WHEN status='verified_supported' THEN 1 ELSE 0 END), 0) AS verified,
              COALESCE(SUM(CASE WHEN status LIKE 'rejected_%' OR status='no_evidence' THEN 1 ELSE 0 END), 0) AS withheld,
              ROUND(COALESCE(AVG(latency_ms),0)) AS average_latency_ms,
              COALESCE(SUM(corrections),0) AS corrections,
              COUNT(expected_match) AS benchmark_count,
              COALESCE(SUM(expected_match),0) AS benchmark_matches
            FROM rag_runs WHERE user_id=?
        """, (user_id,)).fetchone()
        recent = conn.execute("""
            SELECT history_id, question, mode, status, retrieved_count, corrections,
              latency_ms, expected_answer, expected_match, created_at
            FROM rag_runs WHERE user_id=? ORDER BY history_id DESC LIMIT 20
        """, (user_id,)).fetchall()
    return {"stats": dict(stats), "recent": [dict(row) for row in recent]}
