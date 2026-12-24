"""Spec item 3: a bad provider reply is a visible error, never source text spoken as translation."""
import io
import json

import pytest

from backend import providers


class _Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _adapter(monkeypatch, body: bytes):
    monkeypatch.setattr(providers, "_resolve_auth_headers", lambda p, url: {})
    a = providers.ProviderMTAdapter("openrouter")
    monkeypatch.setattr(providers._HTTP_OPENER, "open", lambda req, timeout=0: _Resp(body))
    return a


@pytest.mark.parametrize("body", [
    json.dumps({"choices": []}).encode(),
    json.dumps({"choices": [{"message": {"content": "   "}}]}).encode(),
    json.dumps({"choices": [{"message": {"content": None}}]}).encode(),
    json.dumps({"error": "rate limited"}).encode(),
    json.dumps([1, 2]).encode(),
    b"<html>502</html>",
])
def test_bad_reply_raises(monkeypatch, body):
    a = _adapter(monkeypatch, body)
    with pytest.raises(providers.ProviderReplyError):
        a.translate("Hello there", "en", "sk")


def test_good_reply_returns_translation(monkeypatch):
    a = _adapter(monkeypatch, json.dumps({"choices": [{"message": {"content": " Ahoj "}}]}).encode())
    assert a.translate("Hello", "en", "sk")[0] == "Ahoj"
