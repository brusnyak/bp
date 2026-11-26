# BP demo script — LHC technical coordinator (60–90 s video)

**Target:** Multi-language live speech translation, measured, local pipeline. Any language pair the models support works by swapping engines per route.

**Hardware:** Mac M1 Pro, 16 GB (or NVIDIA box); Chrome/Edge; headphones.

## What to show (in order)

| # | Beat | What the viewer sees/hears | Evidence file |
|---|------|----------------------------|---------------|
| 1 | Intro (≈10 s) | "This is BP — local speech translation and live captions. Everything runs on this machine; no cloud speech service." Show hardware label and `localhost:8000` open. | `README.md` |
| 2 | Speak English | Read EN section A into the microphone, e.g. "Good morning, and welcome to this live demonstration of speech translation." | reading script |
| 3 | Transcription + translation | Show incoming transcript, then translation appearing below it in the chosen target language. | live page (WebSocket `transcript` / `translation`) |
| 4 | Translation speech + captions | Play the generated target-language audio while captions display. | pipeline TTS (Piper default voice) |
| 5 | Measured latency | Show the lag number with defined start/end: end of speech → first translated audio. Median 0.79 s, p90 1.39 s on this configuration (one run, generated audio). | `documentation/evidence/2026-11-15/D_wait05.json` + `.score.txt` |
| 6 | Room mode (multi-listener) | Open the room link/QR on a second device; each listener picks their own language and hears the same speaker translated simultaneously. | room page (`/ui/room/room.html` or `/ui/listen/listen.html?room=ID`) |
| 7 | What needs more | "Additional language pairs and cloned voices need better compute (GPU)." | STATUS.md limits |

## Exact configuration

- `make run PRESET=mac` → `http://localhost:8000`
- Direction: any configured pair (default pair from the page; other pairs configurable per route)
- STT: Whisper turbo (MLX), `agree_short` cutting strategy, `mic=raw` (echo cancellation/AGC off)
- MT: Opus-MT (CTranslate2) — per route pair
- TTS: Piper generic voice — per target language
- Latency target: median ≤ 2.0 s, p90 ≤ 4.5 s (per `NEAR_REALTIME_GOAL.md`)

## Recording procedure

1. Open `http://localhost:8000` in Chrome/Edge. Select your direction. Press Start.
2. Record screen + system audio (QuickTime / OBS). Speak clearly at steady pace.
3. Capture the lag number as it settles (median/p90) — that's the measured evidence.
4. Open a second device on the room link/QR to show multi-listener, per-language audio.
5. End with the limitations beat.

## What NOT to present as live

- Batch TTS, model-loading success, or synthetic replay are **not** proof of real-time cloned-voice performance.
- If the live mic run can't be reproduced reliably, use the pre-rendered proof clip `processed/e2e_ensk_sk.wav` and label it clearly as recorded input/replay.

## Evidence to attach

- `documentation/evidence/2026-11-15/D_wait05.json` — route run, median lag 0.792 s, p90 1.387 s
- `documentation/evidence/2026-11-15/D_wait05.score.txt` — scored PASS on all 4 criteria
- `documentation/evidence/2026-11-15/A_baseline.json` / `.score.txt` — previous setting comparison
- `documentation/reading_script_multilingual.md` — EN/SK/DE sentences to read
