"""Fish Audio adapter: free model by default, saved voice preferred, never a paid model by accident."""
import io, json, os, wave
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


# --- OpenRouter TTS (Fish S3 Pro free): stateless clone request, chunked PCM stream ---------------------------------
def test_openrouter_tts_sends_clone_reference_and_streams_pcm(monkeypatch, tmp_path):
    import soundfile as sf
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    ref = tmp_path / "me.wav"; sf.write(str(ref), np.zeros(24000, np.float32), 24000)
    pcm = (np.ones(44100, np.int16) * 1000).tobytes() + b"\x01"   # 1 s plus a stray odd byte
    seen = {}
    def fake(req, timeout=0):
        seen["body"] = json.loads(req.data); seen["url"] = req.full_url; return _R(pcm)
    monkeypatch.setattr(providers._HTTP_OPENER, "open", fake)
    t = providers.resolve_tts_for_provider("openrouter")
    chunks = list(t.synthesize_stream("Ahoj", "sk", str(ref)))
    assert seen["url"].endswith("/audio/speech") and seen["body"]["model"] == "fish-audio/s3-pro:free" and seen["body"]["response_format"] == "pcm"
    ref0 = seen["body"]["input_references"][0]
    assert ref0["type"] == "input_audio" and ref0["input_audio"]["data"].startswith("data:audio/wav;base64,")
    assert len(chunks) >= 4 and abs(sum(len(c) for c in chunks) - 44100) <= 1   # odd byte dropped, nothing lost


def test_openrouter_tts_empty_reply_is_an_error(monkeypatch):
    import pytest
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setattr(providers._HTTP_OPENER, "open", lambda req, timeout=0: _R(b""))
    with pytest.raises(providers.ProviderReplyError):
        list(providers.resolve_tts_for_provider("openrouter").synthesize_stream("Ahoj", "sk"))


def test_fish_clip_becomes_a_saved_voice_once(monkeypatch, tmp_path):
    import soundfile as sf
    for k in ("FISH_MODEL", "FISH_REFERENCE_ID", "FISHAUDIO_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FISH_API_KEY", "x")
    ref = tmp_path / "me.wav"; sf.write(str(ref), np.zeros(24000, np.float32) + 0.01, 24000)
    calls = []
    def fake(req, timeout=0):
        calls.append(req.full_url)
        if req.full_url.endswith("/model"):
            return _R(json.dumps({"_id": "voice123"}).encode())
        calls.append(json.loads(req.data).get("reference_id"))
        return _R(np.zeros(8820, np.int16).tobytes())
    monkeypatch.setattr(providers._HTTP_OPENER, "open", fake)
    monkeypatch.setattr(providers, "__file__", str(tmp_path / "backend" / "providers.py"))   # keeps cache/fish_voices.json in tmp
    t = providers.FishSpeechAPITTS()
    list(t.synthesize_stream("Ahoj", "sk", str(ref))); list(t.synthesize_stream("Znova", "sk", str(ref)))
    assert sum(1 for c in calls if str(c).endswith("/model")) == 1 and calls.count("voice123") == 2
