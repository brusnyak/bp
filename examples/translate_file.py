#!/usr/bin/env python3
"""Translate an audio file through a running BP server using only the public API.

    python examples/translate_file.py in.wav --source en --target sk --out out.wav
    python examples/translate_file.py in.wav --source en --target sk --tts openrouter_tts_api --voice me.wav
    BP_URL=http://host:8000 python examples/translate_file.py in.wav --source sk --target en

Flow (see documentation/INTEGRATION.md section 4): POST /api/guest -> WS /ws?token=
-> config_update -> start -> 16 kHz mono float32 frames -> stop. Prints source and
translated text; writes the translated speech to --out. Exit code 1 on any server error.
Needs: websockets, soundfile, numpy, librosa (all in requirements.txt).
"""
import argparse, asyncio, io, json, os, ssl, sys, urllib.error, urllib.parse, urllib.request

import numpy as np
import soundfile as sf
import websockets

RATE, FRAME = 16000, 16000 // 10 * 2  # 200 ms frames


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != RATE:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=RATE)
    return np.concatenate([x, np.zeros(int(RATE * 2), np.float32)])  # trailing silence closes the last segment


def frag(m, key):
    """Final results, plus committed fragments (non-final, ending in "...": their audio was already spoken)."""
    return m.get("is_final", True) or m[key].rstrip().endswith("...")


async def run(a):
    base = os.environ.get("BP_URL", "http://localhost:8000").rstrip("/")
    ctx = ssl._create_unverified_context() if base.startswith("https") else None
    tok = json.load(urllib.request.urlopen(urllib.request.Request(base + "/api/guest", data=b"", method="POST"), context=ctx))["token"]
    ws_url = base.replace("http", "ws", 1) + f"/ws?token={tok}"
    audio, src_text, dst_text, wavs, errors = load(a.input), [], [], [], []
    uploaded = None
    async with websockets.connect(ws_url, max_size=None, ssl=ctx) as ws:
        cfg = {"type": "config_update", "source_lang": a.source, "target_lang": a.target}
        if a.voice:   # upload a reference clip once, then speak the translation in that voice (needs a cloning engine, e.g. --tts openrouter_tts_api)
            import uuid
            b = uuid.uuid4().hex
            body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{os.path.basename(a.voice)}\"\r\n"
                    f"Content-Type: application/octet-stream\r\n\r\n").encode() + open(a.voice, "rb").read() + f"\r\n--{b}--\r\n".encode()
            r = urllib.request.Request(base + "/api/voice-reference", data=body, method="POST",
                                       headers={"Authorization": f"Bearer {tok}", "Content-Type": f"multipart/form-data; boundary={b}"})
            try:
                uploaded = json.load(urllib.request.urlopen(r, context=ctx))["name"]
            except urllib.error.HTTPError as e:
                sys.exit(f"voice upload refused (HTTP {e.code}): {e.read().decode('utf-8', 'replace')[:160]}")
            cfg["speaker_wav_path"] = uploaded
        if a.tts: cfg["tts_model_choice"] = a.tts
        if a.strategy: cfg["strategy"] = a.strategy
        await ws.send(json.dumps(cfg))
        while True:  # wait for models
            m = json.loads(await asyncio.wait_for(ws.recv(), a.timeout))
            if m.get("type") == "error": errors.append(m.get("message"))
            if m.get("type") == "models_loading_status" and m.get("fully_loaded"): break
            if errors: sys.exit("server error: " + errors[0])
        await ws.send(json.dumps({"type": "start"}))

        async def reader():
            while True:
                m = await ws.recv()
                if isinstance(m, bytes): wavs.append(m); continue
                m = json.loads(m)
                t = m.get("type")
                if t == "transcription_result" and m.get("transcribed") and frag(m, "transcribed"): src_text.append(m["transcribed"].rstrip(".").strip() if not m.get("is_final", True) else m["transcribed"])
                elif t == "translation_result" and m.get("translated") and frag(m, "translated"): dst_text.append(m["translated"].rstrip(".").strip() if not m.get("is_final", True) else m["translated"])
                elif t == "error": errors.append(m.get("message"))
        task = asyncio.create_task(reader())
        for i in range(0, len(audio), FRAME // 2):
            await ws.send(audio[i:i + FRAME // 2].astype("<f4").tobytes())
            await asyncio.sleep(0.1 / a.speed)   # real-time pace by default: the streaming recogniser expects speech to arrive as it is spoken
        # Let queued segments finish before stopping: wait until the server has been quiet for --idle seconds.
        loop, quiet_since, seen = asyncio.get_running_loop(), None, -1
        deadline = loop.time() + a.settle
        while loop.time() < deadline and not task.done():
            n = len(src_text) + len(dst_text) + len(wavs)
            if n != seen: seen, quiet_since = n, loop.time()
            elif n and loop.time() - quiet_since > a.idle: break
            await asyncio.sleep(0.25)
        await ws.send(json.dumps({"type": "stop"}))
        task.cancel()
    if uploaded:   # the server keeps at most 5 references per installation: leave nothing behind
        try:
            urllib.request.urlopen(urllib.request.Request(base + "/api/voice-reference?name=" + urllib.parse.quote(uploaded), method="DELETE", headers={"Authorization": f"Bearer {tok}"}), context=ctx)
        except urllib.error.URLError:
            pass
    if errors: sys.exit("server error: " + "; ".join(map(str, errors)))
    print("source:    ", " ".join(src_text)); print("translated:", " ".join(dst_text))
    if not dst_text or not wavs: sys.exit("no translation or no audio came back")
    parts, sr = [], None
    for w in wavs:
        d, sr = sf.read(io.BytesIO(w), dtype="float32"); parts.append(d)
    sf.write(a.out, np.concatenate(parts), sr); print(f"wrote {a.out} ({sum(map(len, parts)) / sr:.1f} s)")


p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("input"); p.add_argument("--source", required=True); p.add_argument("--target", required=True)
p.add_argument("--out", default="translated.wav"); p.add_argument("--tts", help="engine id, e.g. piper")
p.add_argument("--voice", help="reference clip of the voice to speak in (WAV/M4A/MP3, max 60 s)")
p.add_argument("--speed", type=float, default=1.0, help="send audio this many times faster than real time (above 1 can drop streamed fragments)")
p.add_argument("--strategy", help="speech cutting: phrase (most accurate), agree_short (fastest start), clause, agree, chunks")
p.add_argument("--timeout", type=float, default=120); p.add_argument("--settle", type=float, default=60, help="max seconds to wait for results after the audio is sent")
p.add_argument("--idle", type=float, default=4, help="seconds of silence from the server that mean it has finished")
asyncio.run(run(p.parse_args()))
