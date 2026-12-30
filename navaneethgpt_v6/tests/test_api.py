from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import database
from backend.app.main import app


def test_auth_history_and_session_revocation(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "api-test.db")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-long-enough-12345")

    with TestClient(app) as client:
        registration = client.post(
            "/api/v1/auth/register",
            json={"username": "test_user", "password": "strong-password-123"},
        )
        assert registration.status_code == 201

        login = client.post(
            "/api/v1/auth/login",
            json={"username": "test_user", "password": "strong-password-123"},
        )
        assert login.status_code == 200
        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        me = client.get("/api/v1/auth/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["username"] == "test_user"

        patterns = client.post(
            "/api/v1/patterns",
            headers=headers,
            json={"input_text": "qwerty111aaa", "playful_guess": False},
        )
        assert patterns.status_code == 200

        history = client.get("/api/v1/history", headers=headers)
        assert history.status_code == 200
        assert len(history.json()) == 1

        # A different account must not see this user's analysis records.
        other_registration = client.post(
            "/api/v1/auth/register",
            json={"username": "other_user", "password": "another-strong-password"},
        )
        assert other_registration.status_code == 201
        other_login = client.post(
            "/api/v1/auth/login",
            json={"username": "other_user", "password": "another-strong-password"},
        )
        other_headers = {"Authorization": f"Bearer {other_login.json()['access_token']}"}
        other_history = client.get("/api/v1/history", headers=other_headers)
        assert other_history.status_code == 200
        assert other_history.json() == []

        logout = client.post("/api/v1/auth/logout", headers=headers)
        assert logout.status_code == 200

        rejected = client.get("/api/v1/auth/me", headers=headers)
        assert rejected.status_code == 401
