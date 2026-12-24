"""ZONOS3-Mini in saved-voice mode, served by a local process (scripts/zonos3_serve.sh).

The speaker's clip is turned into a 192-number embedding once and cached; every
request then sends the embedding, so the server never needs its two large
reference encoders. If the server is not reachable, Piper speaks instead.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional, Tuple
from urllib.request import Request, urlopen

import numpy as np

logger = logging.getLogger(__name__)

BASE_URL = os.environ.get("ZONOS3_URL", "http://127.0.0.1:1919").rstrip("/")
VOICE_DIR = Path(__file__).resolve().parents[2] / "cache" / "zonos3_voices"
RATE = 44100
AUDIBLE = 0.02
KEEP_BEFORE_SPEECH = int(0.05 * RATE)


def _open(path: str, body: Optional[dict] = None, headers: Optional[dict] = None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(BASE_URL + path, data=data,
                  headers={"Content-Type": "application/json", **(headers or {})})
    return urlopen(req, timeout=60)


def _piper_for(language: str):
    from backend.registry import target_tts_engine
    from backend.tts.base import TTS_ENGINES

    return TTS_ENGINES[target_tts_engine("piper", language)]()


class Zonos3TTS:
    SUPPORTS_CLONING = True
    SUPPORTS_STREAMING = True
    LANGUAGE_OVERRIDES: dict = {}
    sample_rate = RATE

    def __init__(self):
        self._voices: dict = {}
        self._piper: dict = {}

    def _voice(self, clip_path: str) -> str:
        """Base64 .npy embedding of the clip, created once and kept on disk."""
        clip = Path(clip_path).read_bytes()
        key = hashlib.sha256(clip).hexdigest()
        if key not in self._voices:
            saved = VOICE_DIR / f"{key}.npy"
            if not saved.exists():
                session = {"X-TTS-Session-ID": "bp-gateway"}
                with _open("/v2/speakers", {"speaker_audio_base64": base64.b64encode(clip).decode(),
                                            "speaker_audio_name": Path(clip_path).name}, session) as r:
                    voice_id = json.load(r)["id"]
                with _open(f"/v2/speakers/{voice_id}/embedding", headers=session) as r:
                    embedding = json.load(r)["embedding"]
                VOICE_DIR.mkdir(parents=True, exist_ok=True)
                np.save(saved, np.asarray(embedding, dtype=np.float32))
            self._voices[key] = base64.b64encode(saved.read_bytes()).decode()
        return self._voices[key]

    def _request(self, text: str, language: str, speaker_wav_path: Optional[str]):
        body = {"text": text, "stream": True, "format": "pcm", "speaker_mode": "embedding",
                "language": {"en": "en_us"}.get(language, language)}
        if speaker_wav_path and os.path.exists(speaker_wav_path):
            body["speaker_embedding_base64"] = self._voice(speaker_wav_path)
            body["speaker_embedding_name"] = "voice.npy"
        return _open("/v2/generate", body)

    def _pcm(self, response):
        """float32 chunks from the response, without the silence before speech."""
        pending, started, held = b"", False, np.zeros(0, dtype=np.float32)
        with response:
            while data := response.read(8192):
                pending += data
                whole = len(pending) // 4 * 4
                chunk, pending = np.frombuffer(pending[:whole], dtype="<f4"), pending[whole:]
                if not started:
                    held = np.concatenate([held, chunk])
                    loud = np.flatnonzero(np.abs(held) > AUDIBLE)
                    if not len(loud):
                        held = held[-KEEP_BEFORE_SPEECH:]
                        continue
                    started, chunk = True, held[max(0, loud[0] - KEEP_BEFORE_SPEECH):]
                if len(chunk):
                    yield chunk

    def _fallback(self, text: str, language: str) -> np.ndarray:
        if language not in self._piper:
            self._piper[language] = _piper_for(language)
        wav, rate, _ = self._piper[language].synthesize(text, language=language)
        wav = np.asarray(wav, dtype=np.float32)
        # Linear resampling is enough for a spoken fallback; callers expect self.sample_rate.
        return np.interp(np.linspace(0, len(wav) - 1, int(len(wav) * RATE / rate)),
                         np.arange(len(wav)), wav).astype(np.float32)

    def synthesize_stream(self, text: str, language: str = "en",
                          speaker_wav_path: Optional[str] = None, **_):
        try:
            response = self._request(text, language, speaker_wav_path)
        except OSError as error:  # URLError and HTTPError are OSError
            logger.warning("Zonos3 server unavailable (%s); speaking with Piper", error)
            yield self._fallback(text, language)
            return
        yield from self._pcm(response)

    def synthesize(self, text: str, language: str = "en",
                   speaker_wav_path: Optional[str] = None) -> Tuple[np.ndarray, int, float]:
        start = time.perf_counter()
        chunks = list(self.synthesize_stream(text, language, speaker_wav_path))
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return wav, RATE, time.perf_counter() - start
