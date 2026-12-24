"""Zonos3 saved-voice adapter against a fake local server (no model, no network)."""
import base64
import io
import json

import numpy as np
import pytest

from backend.tts import zonos3_tts
from backend.tts.zonos3_tts import Zonos3TTS

SILENCE = np.zeros(44100, dtype="<f4")
TONE = np.full(4410, 0.5, dtype="<f4")


class FakeServer:
    def __init__(self, down=False):
        self.down, self.calls = down, []

    def __call__(self, req, timeout=None):
        if self.down:
            raise OSError("connection refused")
        path = req.full_url.split("1919", 1)[1]
        body = json.loads(req.data) if req.data else None
        self.calls.append((path, body))
        if path == "/v2/speakers":
            return io.BytesIO(json.dumps({"id": "v1"}).encode())
        if path == "/v2/speakers/v1/embedding":
            return io.BytesIO(json.dumps({"id": "v1", "embedding": [0.1] * 192}).encode())
        return io.BytesIO(SILENCE.tobytes() + TONE.tobytes())


@pytest.fixture
def server(monkeypatch, tmp_path):
    fake = FakeServer()
    monkeypatch.setattr(zonos3_tts, "urlopen", fake)
    monkeypatch.setattr(zonos3_tts, "VOICE_DIR", tmp_path / "voices")
    return fake


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "me.wav"
    path.write_bytes(b"RIFF-fake-clip")
    return str(path)


def test_voice_is_saved_once_and_requests_use_embedding_mode(server, clip):
    tts = Zonos3TTS()
    tts.synthesize("Hello.", "en", clip)
    tts.synthesize("Ahoj.", "sk", clip)
    paths = [p for p, _ in server.calls]
    assert paths.count("/v2/speakers") == 1
    bodies = [b for p, b in server.calls if p == "/v2/generate"]
    assert [b["language"] for b in bodies] == ["en_us", "sk"]
    assert all(b["speaker_mode"] == "embedding" and b["stream"] and b["format"] == "pcm" for b in bodies)
    assert all("speaker_audio_base64" not in b for b in bodies)
    saved = np.load(io.BytesIO(base64.b64decode(bodies[0]["speaker_embedding_base64"])))
    assert saved.shape == (192,)


def test_leading_silence_is_trimmed(server):
    wav, rate, _ = Zonos3TTS().synthesize("Hello.", "en")
    assert rate == 44100
    assert len(wav) == len(TONE) + int(0.05 * 44100)


def test_server_down_speaks_with_piper_at_the_same_rate(server, monkeypatch):
    server.down = True

    class Piper:
        def synthesize(self, text, language="en", speaker_wav_path=None):
            return np.ones(22050, dtype=np.float32), 22050, 0.0

    monkeypatch.setattr(zonos3_tts, "_piper_for", lambda language: Piper())
    chunks = list(Zonos3TTS().synthesize_stream("Hello.", "en"))
    assert sum(len(c) for c in chunks) == 44100


def test_engine_is_registered_and_selectable():
    from backend.registry import engines, target_tts_engine
    from backend.tts.base import TTS_ENGINES

    assert "zonos3" in TTS_ENGINES
    assert target_tts_engine("zonos3", "sk") == "zonos3"
    assert any(c.name == "zonos3" for c in engines("tts"))
