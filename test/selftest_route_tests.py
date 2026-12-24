"""POST /api/pipeline/selftest: speaks a fixed sentence, runs it through the loaded STT, MT and TTS."""
import numpy as np
from fastapi.testclient import TestClient

import app as app_module
from backend import main as backend_main


class _Seg:
    def __init__(self, text):
        self.text = text


class _STT:
    def transcribe_audio(self, wav, sr, language=None, **kw):
        assert sr == 16000 and len(wav) > 0
        return [_Seg("good morning")], 0.2, language


class _MT:
    def translate(self, text, src, tgt):
        return "dobré ráno", 0.1


class _TTS:
    def synthesize(self, text, language="en", **kw):
        return np.zeros(22050, dtype=np.float32), 22050, 0.3


def _client(monkeypatch, host="127.0.0.1"):
    async def fake_init(client_info, source_lang, target_lang, tts_model_choice, **kw):
        backend_main.active_sessions[client_info] = {
            "stt_model": _STT(), "mt_models": {f"{source_lang}-{target_lang}": _MT()},
            "tts_engine": _TTS(), "session_config": {}}
        return {"status": "success"}
    async def fake_voice(session_data, *args):
        session_data["tts_engine"] = _TTS()
        session_data["session_config"]["tts_model_choice"] = "piper"
    monkeypatch.setattr(backend_main, "_initialize_tts_models", fake_voice)
    monkeypatch.setattr(backend_main, "initialize_all_models", fake_init)
    monkeypatch.setattr(backend_main, "cleanup_session_models", lambda _: None)
    client = TestClient(app_module.app, base_url="http://localhost", client=(host, 5000))
    token = client.post("/api/guest").json()["token"]
    return client, {"Authorization": f"Bearer {token}"}


def test_selftest_reports_each_stage(monkeypatch):
    client, headers = _client(monkeypatch)
    r = client.post("/api/pipeline/selftest", json={"src": "en", "tgt": "sk"}, headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["transcribed"] == "good morning"
    assert body["translated"] == "dobré ráno"
    m = body["metrics"]
    assert m["total_latency"] == round(m["stt_time"] + m["mt_time"] + m["tts_time"], 3)
    assert not [k for k in backend_main.active_sessions if k.startswith("selftest_")]


def test_selftest_is_operator_only(monkeypatch):
    client, headers = _client(monkeypatch, host="192.168.1.20")
    assert client.post("/api/pipeline/selftest", json={}, headers=headers).status_code == 403


def test_selftest_rejects_unknown_language(monkeypatch):
    client, headers = _client(monkeypatch)
    r = client.post("/api/pipeline/selftest", json={"src": "xx", "tgt": "sk"}, headers=headers)
    assert r.status_code == 400
