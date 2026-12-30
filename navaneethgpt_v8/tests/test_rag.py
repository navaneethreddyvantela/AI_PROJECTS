from fastapi.testclient import TestClient

from backend.app import database, rag_service
from backend.app import main as main_module
from backend.app.main import app


def _register_and_login(client, username: str) -> dict[str, str]:
    registration = client.post(
        "/api/v1/auth/register",
        json={"username": username, "password": "secure-test-password"},
    )
    assert registration.status_code == 201
    login = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": "secure-test-password"},
    )
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def test_document_upload_is_account_scoped_and_deletable(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "rag-test.db")
    monkeypatch.setattr(main_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main_module, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-long-enough-for-navaneethgpt-123")
    monkeypatch.setattr(rag_service, "process_pdf", lambda *_args: (2, 3))
    monkeypatch.setattr(rag_service, "delete_document_vectors", lambda *_args: None)

    with TestClient(app) as client:
        owner_headers = _register_and_login(client, "pdf_owner")
        other_headers = _register_and_login(client, "pdf_other")

        uploaded = client.post(
            "/api/v1/documents/upload",
            headers=owner_headers,
            files={"file": ("sample.pdf", b"%PDF-1.4 fake test payload", "application/pdf")},
        )
        assert uploaded.status_code == 201, uploaded.text
        document = uploaded.json()
        assert document["file_name"] == "sample.pdf"
        assert document["page_count"] == 2
        assert document["chunk_count"] == 3

        owner_docs = client.get("/api/v1/documents", headers=owner_headers)
        other_docs = client.get("/api/v1/documents", headers=other_headers)
        assert owner_docs.status_code == 200
        assert len(owner_docs.json()) == 1
        assert other_docs.status_code == 200
        assert other_docs.json() == []

        forbidden_delete = client.delete(
            f"/api/v1/documents/{document['id']}", headers=other_headers
        )
        assert forbidden_delete.status_code == 404

        deleted = client.delete(
            f"/api/v1/documents/{document['id']}", headers=owner_headers
        )
        assert deleted.status_code == 200
        assert client.get("/api/v1/documents", headers=owner_headers).json() == []


def test_rag_question_saves_answer_and_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "rag-answer-test.db")
    monkeypatch.setattr(main_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main_module, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-long-enough-for-navaneethgpt-123")
    monkeypatch.setattr(rag_service, "process_pdf", lambda *_args: (1, 1))
    monkeypatch.setattr(rag_service, "answer_question", lambda *_args: {
        "answer": "The document states that retrieval returns relevant passages [S1].",
        "sources": [{
            "reference": "[S1]", "document_id": "doc-1", "file_name": "sample.pdf",
            "page_number": 1, "score": 0.91, "excerpt": "Relevant passage from the test PDF."
        }],
        "retrieved_count": 1,
    })

    with TestClient(app) as client:
        headers = _register_and_login(client, "rag_ask_user")
        upload = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={"file": ("sample.pdf", b"%PDF-1.4 fake test payload", "application/pdf")},
        )
        assert upload.status_code == 201
        document_id = upload.json()["id"]

        response = client.post(
            "/api/v1/documents/ask",
            headers=headers,
            json={"question": "What does the document say about retrieval?", "document_ids": [document_id], "top_k": 5},
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["retrieved_count"] == 1
        assert result["sources"][0]["page_number"] == 1
        assert result["history_id"] > 0

        history = client.get("/api/v1/history", headers=headers).json()
        assert len(history) == 1
        assert history[0]["analysis_type"] == "RAG document question"
        assert "sample.pdf, page 1" in history[0]["result_text"]


def test_chunking_preserves_overlap_and_hash_vectors_are_normalized():
    chunks = rag_service.split_text("word " * 220, chunk_size=300, overlap=60)
    assert len(chunks) > 2
    assert all(chunks)
    assert chunks[0][-40:] in chunks[1]

    vector = rag_service._hash_embedding("RAG retrieval తెలుగు document search")
    assert len(vector) == rag_service.VECTOR_SIZE
    assert abs(sum(value * value for value in vector) ** 0.5 - 1.0) < 1e-6
    assert vector == rag_service._hash_embedding("RAG retrieval తెలుగు document search")
