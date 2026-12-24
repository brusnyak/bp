# Presentation test: from clone to a working demo

Goal: someone with no context gets a working live translation in about 15 minutes (plus one-time model downloads).

## Three modes (clean naming)

| Mode | Purpose | Direction |
|------|---------|-----------|
| **Live speech** | Single speaker configures mic/output/direction and translates mid-sentence | 1 → self |
| **Presentation** | One presenter → many listeners, each hears in their own language | 1 → N |
| **Room** | N participants ↔ N participants, each in their own language (bidirectional) | N ↔ N |

Live speech and Presentation are built today. Room is the new bidirectional addition (see `documentation/ROOM_MODE_SPEC.md`).

## Start

Install once with the command in the [README](../README.md#quick-start), then run `bp` from any folder. `bp status` and `bp logs` show what is running.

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

## If something is off

- Server log: `bp logs`.
- Translation check on a running server: `python3 ~/.bp/scripts/smoke.py en-sk sk-en`
- Replay a recording: `scripts/live/paced_replay.py <file>` prints delay.
