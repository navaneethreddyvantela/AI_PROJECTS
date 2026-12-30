from backend.app.security import decode_access_token, hash_password, verify_password


def test_password_hash_and_verify():
    salt, digest = hash_password("a-strong-test-password")
    assert verify_password("a-strong-test-password", salt, digest)
    assert not verify_password("wrong-password", salt, digest)


def test_token_tamper_is_rejected(monkeypatch, tmp_path):
    from backend.app import security, database

    db_path = tmp_path / "test.db"
    monkeypatch.setattr(database, "DB_PATH", db_path)
    database.init_database()
    salt, digest = hash_password("a-strong-test-password")
    user_id = database.create_user("test_user", salt, digest)

    # Keep signing material local to this isolated test.
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-long-enough-12345")
    token, _jti, _expires_at = security.create_access_token(user_id)
    assert decode_access_token(token) is not None
    assert decode_access_token(token + "tampered") is None
