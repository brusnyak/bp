"""Fish Audio adapter: free model by default, saved voice preferred, never a paid model by accident."""
import io, json, wave
import numpy as np
from backend import providers


def _wav():
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100); w.writeframes(np.zeros(4410, np.int16).tobytes())
    return b.getvalue()


class _R(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _run(monkeypatch, **env):
    for k in ("FISH_MODEL", "FISH_REFERENCE_ID", "FISH_API_KEY", "FISHAUDIO_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FISH_API_KEY", "x")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seen = {}
    def fake(req, timeout=0):
        seen["h"] = {k.lower(): v for k, v in req.header_items()}; seen["body"] = json.loads(req.data); return _R(_wav())
    monkeypatch.setattr(providers._HTTP_OPENER, "open", fake)
    providers.FishSpeechAPITTS().synthesize("Ahoj", "sk")
    return seen


def test_defaults_to_free_model(monkeypatch):
    assert _run(monkeypatch)["h"]["model"] == "s3-pro-free"


def test_saved_voice_is_sent_as_reference_id(monkeypatch):
    seen = _run(monkeypatch, FISH_REFERENCE_ID="abc123")
    assert seen["body"]["reference_id"] == "abc123" and "references" not in seen["body"]


def test_model_override(monkeypatch):
    assert _run(monkeypatch, FISH_MODEL="s3-pro")["h"]["model"] == "s3-pro"
