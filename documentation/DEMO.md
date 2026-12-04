# Presentation test: from clone to a working demo

Goal: someone with no context gets a working live translation in about 15 minutes (plus one-time model downloads).

## Three modes (clean naming)

| Mode | Purpose | Direction |
|------|---------|-----------|
| **Live speech** | Single speaker configures mic/output/direction and translates mid-sentence | 1 → self |
| **Presentation** | One presenter → many listeners, each hears in their own language | 1 → N |
| **Room** | N participants ↔ N participants, each in their own language (bidirectional) | N ↔ N |

Live speech and Presentation are built today. Room is the new bidirectional addition (see `documentation/ROOM_MODE_SPEC.md`).

## One-command plug-and-play (default: Mac; auto-detects nvidia/cpu otherwise)

```bash
# From any directory:
cd ~/Developer/bp-review && make quickstart

# Or explicitly pick a profile:
cd ~/Developer/bp-review && make quickstart PRESET=mac
cd ~/Developer/bp-review && make quickstart PRESET=nvidia
cd ~/Developer/bp-review && make quickstart PRESET=cpu
```

`make quickstart` is idempotent — safe to re-run; it skips steps whose outputs already exist. It auto-detects the operating system (macOS → mac, NVIDIA GPU → nvidia, otherwise → cpu) and a compatible Python 3.10–3.12 interpreter with working `venv`, so system Python 3.14+ no longer breaks setup.

## Open the demo

1. Server starts at **http://localhost:8000** (plain HTTP; mic works, no certificate warning).
2. **Live speech:** open `http://localhost:8000/ui/live-speech/live.html`. Configure mic/output/direction (default English → Slovak), press **Start**, read from `documentation/reading_script_bilingual.md`. Translated voice starts mid-sentence with captions.
3. **Presentation:** presenter opens `http://localhost:8000/ui/live-speech/live.html?room=demo1` (creates room, shows code/link/QR). Each listener opens `http://localhost:8000/ui/listen/listen.html?room=demo1`, picks a language, presses **Start listening**.
4. Use **headphones** so the translation does not feed back into the microphone.

## What works now (verified)

- **Live speech:** English → Slovak and English → German end-to-end (models on disk, self-test passed). English → Czech fixed.
- **Presentation:** backend built and unit-tested; listener page `ui/listen/listen.html` exists; real-model E2E test pending.
- **Models installed:** 4 Piper voices (en/john, sk/lili, de/thorsten, cs/jirka), Whisper base + Slovak fine-tune, MT pairs en↔sk/en↔de/en↔cs.
- **Near real-time:** `agree_short` strategy voices 2–6 agreed words after ~0.8 s; target ≤2.0 s median lag.

## Accounts

No user accounts. Anonymous guest sessions only (POST /api/guest → short-lived token). No registration, login, or user DB. This keeps the demo clean: anyone opens the URL and starts. If you later need persistent preferences (saved language/voice/room history), accounts can be added — but they are not required for the demo.

## Kaggle (MuseTalk lip-sync) — separate from the BP live demo

The Kaggle kernel `yegorby/au-talking-head-musetalk-t4` is a separate GPU pipeline (ref-12s.mov + voice-9.44s.wav → lip-synced output.mp4). It is **not** part of the BP demo.

**Kernel output (result):** `kaggle kernels output yegorby/au-talking-head-musetalk-t4 -p /tmp/kaggle-au/out` → `output.mp4` + `receipt.json`.
**Dataset (inputs):** `kaggle datasets download yegorby/au-talkinghead-media` → `ref-12s.mov`, `voice-9.44s.wav`.

Poll status: `kaggle kernels status yegorby/au-talking-head-musetalk-t4`

## Local coding agent checklist (live browser demo & screen GIF capture)

Run these steps locally (on the target macOS, Linux, or Windows machine with audio hardware and virtualenv installed):

1. **Install & boot the Python server**:
   ```bash
   make quickstart        # or PRESET=mac | nvidia | cpu
   ```
   Verify `http://localhost:8000` serves the UI and `make test` passes.
2. **Walk through all UI modes in Chrome/Edge (or Playwright)**:
   - `/` — confirm the animated preview plays cleanly and **Try your voice** navigates to `/ui/live-speech/live.html`.
   - `/ui/live-speech/live.html` — test live mic -> captions -> translated WAV output (or virtual audio cable via `scripts/audio/setup_windows.ps1` / `setup_macos.py` / `setup_linux.py`).
   - `/ui/listen/listen.html?room=demo1` — verify QR/link listener captions and per-language audio.
   - `/ui/room/room.html` — verify bidirectional two-tab room session.
   - `/ui/models/models.html` — verify hardware detection, installed model readiness, and route selection.
3. **Record or refresh README GIFs (`documentation/visuals/*.gif`)**:
   - Capture browser recordings with Playwright (`recordVideo`) and convert to palette-optimized GIFs via FFmpeg:
     ```bash
     ffmpeg -y -i recording.webm -vf "fps=12,scale=960:-1:flags=lanczos,palettegen" palette.png
     ffmpeg -y -i recording.webm -i palette.png -lavfi "fps=12,scale=960:-1:flags=lanczos [x]; [x][1:v] paletteuse" documentation/visuals/demo-live-speech.gif
     ```

## If something is off

- Server logs: `logs/bp-server.log` (timings, engine names; texts redacted).
- Self-test: `.venv/bin/python scripts/bp selftest`
- Replay a recording: `scripts/live/paced_replay.py <file>` prints delay.
