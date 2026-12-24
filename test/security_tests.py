"""Regression tests for the 2026-09 security audit fixes (see documentation/security_audit_2026-09.md)."""
import os
import time
import uuid
from pathlib import Path

import jwt
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import backend.main as bm
from backend.utils.auth import decode_access_token

API = "/api"


def test_token_signed_with_old_published_secret_is_rejected():
    forged = jwt.encode({"sub": "test@example.com", "exp": int(time.time()) + 3600}, "dev-only-insecure-secret-change-me", algorithm="HS256")
    with pytest.raises(HTTPException) as e:
        decode_access_token(forged)
    assert e.value.status_code == 401


def test_missing_jwt_secret_persists_random_secret(monkeypatch, tmp_path):
    import backend.utils.auth as auth
    monkeypatch.delenv("JWT_SECRET", raising=False)
    path = tmp_path / ".jwt_secret"
    monkeypatch.setattr(auth, "JWT_SECRET_FILE", path)
    secret = auth._jwt_secret()
    assert secret != "dev-only-insecure-secret-change-me" and len(secret) >= 32
    assert path.read_text() == secret == auth._jwt_secret()
    # POSIX mode bits are not meaningful on Windows/NTFS.
    # Windows ACL protection needs a separate platform-specific test.
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600


def test_voice_path_helpers_block_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(bm, "VOICES_DIR", str(tmp_path))
    for bad in ("../x.wav", "..\\x.wav", "/etc/passwd", "sub/../../x.wav"):
        with pytest.raises(HTTPException):
            bm._voice_path(bad)
    assert bm._voice_path("1_ok.wav").startswith(os.path.realpath(tmp_path))
    for bad in ("", "..", "///", "..."):
        with pytest.raises(HTTPException):
            bm._safe_voice_name(bad)
    assert bm._safe_voice_name("my voice_1") == "my voice_1"


def test_speaker_wav_path_limited_to_voices_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(bm, "VOICES_DIR", str(tmp_path))
    inside = str(tmp_path / "1_a.wav")
    assert bm._safe_speaker_wav(inside) == inside
    assert bm._safe_speaker_wav(None) is None
    assert bm._safe_speaker_wav(os.path.abspath(__file__)) is None
    assert bm._safe_speaker_wav("../../../../etc/passwd") is None


def test_delete_cannot_escape_voices_dir(test_client, tmp_path):
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"private")
    token = test_client.post("/api/guest").json()["token"]
    for name in ("../outside.wav", "..\\outside.wav", str(outside)):
        response = test_client.delete("/api/voice-reference", params={"name": name},
                                      headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 400
    assert outside.read_bytes() == b"private"


def test_speaker_voices_json_is_not_served(test_client: TestClient):
    probe = Path("speaker_voices") / "_probe_secret.json"
    probe.parent.mkdir(exist_ok=True)
    probe.write_text("{}", encoding="utf-8")
    try:
        assert test_client.get("/speaker_voices/_probe_secret.json").status_code == 404
        assert test_client.get("/speaker_voices/speaker_voices.json").status_code == 404
    finally:
        probe.unlink(missing_ok=True)


# Keys are bound to hosts: a client-supplied URL must never receive an existing key.
def _auth(env_var, url, monkeypatch):
    from backend.providers import _resolve_auth_headers
    monkeypatch.setenv(env_var, "test-value")
    return _resolve_auth_headers({"id": "p", "env_var": env_var, "base_url": url, "kind": "openai_compatible"}, url)


@pytest.mark.parametrize("url", [
    "https://evil.example/v1",
    "https://openrouter.ai.evil.example/v1",
    "http://openrouter.ai/api/v1",  # plain http would expose the key on the wire
])
def test_key_is_not_sent_to_unbound_host(url, monkeypatch):
    monkeypatch.delenv("BP_KEY_HOSTS", raising=False)
    with pytest.raises(RuntimeError):
        _auth("OPENROUTER_API_KEY", url, monkeypatch)


def test_unrelated_secret_is_never_sent(monkeypatch):
    monkeypatch.delenv("BP_KEY_HOSTS", raising=False)
    with pytest.raises(RuntimeError):
        _auth("JWT_SECRET", "https://evil.example/v1", monkeypatch)


def test_key_goes_to_its_builtin_and_declared_hosts(monkeypatch):
    assert _auth("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", monkeypatch)["Authorization"] == "Bearer test-value"
    monkeypatch.setenv("BP_KEY_HOSTS", "X_KEY=api.example.com, X_KEY=localhost:9000")
    assert "Authorization" in _auth("X_KEY", "https://api.example.com/v1", monkeypatch)
    assert "Authorization" in _auth("X_KEY", "http://localhost:9000/v1", monkeypatch)


def test_unbound_loopback_sidecar_works_without_receiving_a_key(monkeypatch):
    monkeypatch.delenv("BP_KEY_HOSTS", raising=False)
    assert "Authorization" not in _auth("OPENROUTER_API_KEY", "http://127.0.0.1:8880/v1", monkeypatch)
