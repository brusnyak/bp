"""Streaming (online) speech-to-text engines.

Push PCM16 16 kHz mono audio as it arrives from the microphone; get committed
text back as the speaker talks — no 2 s chunk floor, no "two decodes agree"
decode loop, no waiting for silence.

These engines expose the **sync** interface the room/incremental pipeline already
uses (`open_stream`, `stream_feed`, called through `run_in_executor`), so they
drop straight into `backend/main.py`'s `_incremental_step` / `_incremental_close`:

    stream = stt.open_stream(language)          # one recognition stream
    words = stt.stream_feed(stream, audio_np)   # [(text, start_s, end_s), ...]
    words = stt.stream_feed(stream, tail, True) # flush at segment end

Two backends:
  * ``nemotron_streaming`` — NVIDIA Nemotron 3.5 ASR Streaming 0.6B served by
    SGLang-Omni (`/v1/realtime` native WebSocket streaming). The T4 path.
    Persistent encoder state pool, 20 ms native PCM units, CUDA-graph capture.
    Requires a running SGLang-Omni server (started separately on the T4).
  * ``whisper_streaming`` — vendored ufal ``whisper_streaming``
    (`OnlineASRProcessor`: insert_audio_chunk / process_iter). Mac / CPU
    fallback.

Registered under stage ``stt``; select via ``BP_STT_ENGINE=nemotron_streaming|whisper_streaming``.
Whisper (`faster_whisper`) remains the fallback.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

AUDIO_SAMPLE_RATE = 16000
# 20 ms PCM16 mono = 640 bytes — Nemotron's native streaming unit.
PCM_FRAME_BYTES = 640
Word = Tuple[str, float, float]   # (text, start_s, end_s)


class StreamingSTT:
    """Base: one recognition stream, sync ``open_stream`` / ``stream_feed``."""

    def open_stream(self, language: Optional[str] = None):  # pragma: no cover - base
        raise NotImplementedError

    def stream_feed(
        self, stream, audio_np: np.ndarray, final: bool = False
    ) -> List[Word]:  # pragma: no cover - base
        raise NotImplementedError

    def close_stream(self, stream) -> None:  # pragma: no cover - base
        pass


# ===========================================================================
# Nemotron 3.5 ASR Streaming via SGLang-Omni native WebSocket (/v1/realtime)
# ===========================================================================


class NemotronStreamingSTT(StreamingSTT):
    """Nemotron 3.5 ASR Streaming 0.6B over SGLang-Omni `/v1/realtime`.

    The server is started separately::

        sgl-omni serve \
          --model-path nvidia/nemotron-3.5-asr-streaming-0.6b \
          --enable-realtime \
          --asr.factory.num_lookahead_tokens 3 \
          --asr.factory.max_batch_wait_ms 2 \
          --asr.factory.enable_encoder_cuda_graph true \
          --port 8000

    One WebSocket session = one recognition stream. We send 20 ms PCM16 frames
    and collect ``response.output_text.delta`` events; the model's RNN-T emits
    committed tokens as soon as they're stable (no chunking, no agreement
    loop).

    Because the pipeline calls ``open_stream`` / ``stream_feed`` through
    ``run_in_executor`` (sync), this engine runs its own asyncio event loop on
    a background thread and bridges via ``run_coroutine_threadsafe``.
    """

    def __init__(
        self,
        language: Optional[str] = None,
        host: str = "localhost",
        port: int = 8000,
        model: str = "nvidia/nemotron-3.5-asr-streaming-0.6b",
        **kwargs,
    ):
        import websockets  # imported here so the module imports on torch-free installs

        self.language = language
        self.host = host
        self.port = port
        self.model = model
        self._websockets = websockets
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._started = threading.Event()
        self._streams: dict = {}   # id(stream) -> {ws, queue, closed}

    # -- background event loop ----------------------------------------------

    def _start_loop(self) -> None:
        if self._thread is not None:
            return

        def _run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._started.set()
            self._loop.run_forever()

        self._thread = threading.Thread(target=_run, daemon=True,
                                        name="nemotron-streaming-loop")
        self._thread.start()
        self._started.wait(timeout=10)

    def _coro(self, coro):
        self._start_loop()
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=60)

    # -- public sync interface ---------------------------------------------

    def open_stream(self, language: Optional[str] = None):
        lang = language or self.language

        async def _open() -> int:
            url = f"ws://{self.host}:{self.port}/v1/realtime?model={self.model}"
            ws = await self._websockets.connect(url, max_size=None)

            greeting = json.loads(await ws.recv())
            if greeting.get("type") != "session.created":
                raise RuntimeError(f"Nemotron streaming: unexpected greeting {greeting}")

            await ws.send(
                json.dumps(
                    {
                        "event_id": "configure",
                        "type": "session.update",
                        "session": {"output_modalities": ["text"]},
                    }
                )
            )
            updated = json.loads(await ws.recv())
            if updated.get("type") != "session.updated":
                raise RuntimeError(f"Nemotron streaming: session not updated {updated}")

            q: "asyncio.Queue[Optional[List[Word]]]" = asyncio.Queue()
            sid = id(ws)
            self._streams[sid] = {"ws": ws, "queue": q, "closed": False,
                                  "buffer": ""}

            async def _read():
                try:
                    while not self._streams[sid]["closed"]:
                        raw = await ws.recv()
                        event = json.loads(raw)
                        etype = event.get("type")
                        if etype == "response.output_text.delta":
                            delta = event.get("delta", "")
                            if delta:
                                self._streams[sid]["buffer"] += delta
                        elif etype == "response.output_text.done":
                            # Commit what we have as one word span.
                            text = self._streams[sid]["buffer"].strip()
                            self._streams[sid]["buffer"] = ""
                            await q.put([(text, 0.0, 0.0)] if text else [])
                            return
                        elif etype == "error":
                            await q.put(None)
                            return
                except Exception as exc:  # connection closed
                    logger.warning("Nemotron stream %d read loop ended: %s", sid, exc)
                    await q.put(None)

            asyncio.create_task(_read())
            return sid

        sid = self._coro(_open())
        return {"sid": sid, "engine": "nemotron_streaming"}

    def stream_feed(
        self, stream, audio_np: np.ndarray, final: bool = False
    ) -> List[Word]:
        sid = stream["sid"]

        async def _feed() -> Optional[List[Word]]:
            st = self._streams.get(sid)
            if st is None or st["closed"]:
                return None
            ws: object = st["ws"]

            # Send audio in 20 ms native PCM16 units.
            pcm = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            for off in range(0, len(pcm), PCM_FRAME_BYTES):
                chunk = pcm[off : off + PCM_FRAME_BYTES]
                if len(chunk) < PCM_FRAME_BYTES:
                    chunk = chunk + b"\x00" * (PCM_FRAME_BYTES - len(chunk))
                await ws.send(
                    json.dumps(
                        {
                            "event_id": f"audio-{time.perf_counter()}",
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(chunk).decode(),
                            "sglang": {"seq": off // PCM_FRAME_BYTES},
                        }
                    )
                )

            if final:
                await ws.send(
                    json.dumps({"event_id": "end", "type": "sglang.input_audio.end"})
                )
                # Drain the final commit (short block).
                deadline = time.perf_counter() + 2.0
                while time.perf_counter() < deadline:
                    try:
                        words = st["queue"].get_nowait()
                    except Exception:
                        await asyncio.sleep(0.02)
                        continue
                    st["closed"] = True
                    return words if words is not None else []
                st["closed"] = True
                return []
            # Non-final: return whatever is committed right now (non-blocking). Keep stream open
            # across segments; only final=True closes it (see the final branch above).
            try:
                words = st["queue"].get_nowait()
            except Exception:
                return []
            return words if words is not None else []


        return self._coro(_feed())

    def close_stream(self, stream) -> None:
        sid = stream["sid"] if isinstance(stream, dict) else stream
        st = self._streams.get(sid)
        if st and not st["closed"]:
            st["closed"] = True


# ===========================================================================
# Whisper streaming fallback (vendored ufal whisper_streaming)
# ===========================================================================


class WhisperStreamingSTT(StreamingSTT):
    """Whisper streaming via vendored ufal ``whisper_streaming`` (Mac/CPU fallback).

    Wraps ``OnlineASRProcessor``: ``insert_audio_chunk`` + ``process_iter``.
    Emits text confirmed by local agreement (n consecutive updates agree on a
    prefix → committed). No fixed 2 s chunks — the buffer grows and is trimmed
    at sentence boundaries.
    """

    def __init__(
        self,
        language: Optional[str] = None,
        model_size: str = "large-v3-turbo",
        compute_type: str = "int8",
        min_chunk_s: float = 0.6,
        **kwargs,
    ):
        from backend.stt.whisper_streaming_vendor.whisper_online import (
            FasterWhisperASR,
            OnlineASRProcessor,
        )

        self.language = language
        self.model_size = model_size
        self.compute_type = compute_type
        self.min_chunk_s = min_chunk_s
        self._asr = FasterWhisperASR(
            model_size, device="auto", compute_type=compute_type, language=language
        )
        self._proc = OnlineASRProcessor(self._asr)

    def open_stream(self, language: Optional[str] = None):
        lang = language or self.language
        if lang:
            self._proc.asr.transcribe_kwargs["language"] = lang
        # Fresh processor per stream so buffer state doesn't bleed across utterances.
        from backend.stt.whisper_streaming_vendor.whisper_online import (
            OnlineASRProcessor,
        )
        self._proc = OnlineASRProcessor(self._asr)
        return {"engine": "whisper_streaming", "proc": self._proc}

    def stream_feed(
        self, stream, audio_np: np.ndarray, final: bool = False
    ) -> List[Word]:
        proc = stream["proc"]
        seconds = len(audio_np) / AUDIO_SAMPLE_RATE
        proc.insert_audio_chunk(audio_np, 0.0, seconds)
        commit, _ = proc.process_iter()
        words: List[Word] = []
        if commit:
            words = [(commit, 0.0, seconds)]
        if final:
            fin = proc.finish()
            if fin and fin != commit:
                words = [(fin, 0.0, seconds)]
        return words

    def close_stream(self, stream) -> None:
        pass


def make_streaming_stt(
    engine: str,
    language: Optional[str] = None,
    **kwargs,
) -> StreamingSTT:
    """Factory: build a StreamingSTT for the given engine name."""
    engine = (engine or "").lower()
    if engine == "nemotron_streaming":
        return NemotronStreamingSTT(language=language, **kwargs)
    if engine == "whisper_streaming":
        return WhisperStreamingSTT(language=language, **kwargs)
    raise ValueError(
        f"unknown streaming STT engine '{engine}' (known: nemotron_streaming, whisper_streaming)"
    )
