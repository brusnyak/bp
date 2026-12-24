# Start here (2026-12-24)

**Goal:** anyone opens the main page, sees what fits their computer, clicks, and is translating in a meeting.

## Works now

- Live pipeline: speech to text, translation, voice; browser UI in `ui/`.
- Pluggable engines and cloud providers (`backend/registry.py`, `backend/providers.py`).
- Install and run: `install.sh` / `install.ps1`, then `bp` (`scripts/bp_cli.py`).
- Setup page: hardware, recommended route, self-test (`POST /api/pipeline/selftest`), virtual cable guide.
- New: Zonos3 saved voice, opt-in ([ZONOS3.md](ZONOS3.md)).
- New: chosen model and voice reach the providers; German waits for the whole phrase.
- New: `scripts/model_watch.py` lists new speech models.

Check before any merge: `make test && make check-docs && make check-public && make check-ui`

## Checked 2026-12-24
- One-command install, start, translate and stop: Windows, Ubuntu and macOS (CI), an ARM Linux VM, an Apple M1.
- Live page and Presentation (one presenter, one listener) in Chrome with recorded speech as the microphone.
- Not checked: a real microphone, a second physical device, Room page in two browsers, any meeting app, a real hall.
- CPU-only recognition takes 2 to 5 s per sentence on small machines: use a GPU or Apple Silicon for live use.

## Do next, in order

### 1. Real devices and a meeting app
- Listener on a phone over the same network (`BP_HOST=0.0.0.0 bp`; the operator link is in `bp logs`).
- Translated audio into a meeting through a virtual cable; record the delay.

### 2. Stay up to date
- Model watch exists but only **finds** models. Run it: `python scripts/model_watch.py`
  (first run records a baseline). Report: `cache/model_watch/report.md`.
- Weekly run is off; see the comment in `.github/workflows/model-watch.yml`.
- Missing: verify a candidate automatically (license, sk/cs/en, memory, delay, word errors),
  compare with the current pick, offer the switch, keep a way back.
- Never switch engines without that check.

### 3. Any meeting app
- Zoom, Teams, Meet, Slack: translated voice goes into a virtual audio cable, chosen as the app's microphone
  (BlackHole on macOS, VB-CABLE on Windows, a PipeWire or PulseAudio null sink on Linux).
- Guide, detect and test the cable from the setup page. Not built or tested end to end.

### 4. Sounding simultaneous
- Start speaking mid-sentence (`agree_short` exists); German waits for the phrase.
- Listen and speak at once ("full duplex"): echo cancellation, turn detection,
  barge-in (stop or duck when interrupted).
- Match the speaker's pace (prosody follower exists for Piper). For Zonos3, do **not** use its raw `speaking_rate`
  value as is: at 18, short phrases lost words.
- Video sync: live video cannot be slowed without falling further behind. It can be **delayed**,
  for example through OBS virtual camera with a video delay filter (not verified).

### 5. Presentation material
Draft the written report and slides from the official docs of each engine and from measured results in
`documentation/evidence/`. Cite every claim; mark unmeasured ones.

## Open items

| Item | State |
|---|---|
| Security review of recordings and paid-API spending limits | Not finished |
| Speech-to-text benchmark on Mac (Parakeet v3, Nemotron, Whisper small) | Not run |
| Full pipeline plus Zonos3 memory on 16 GB | Not measured |
| Zonos3 in the engine picker UI | Not added; use `BP_TTS_ENGINE=zonos3` |
| Zonos3 one-command install | Not built |
| Piper voice fine-tuning | On hold |

## Rules for this public repository

- No keys, recordings, voice files or personal paths in commits.
- Loopback only by default; only the operator may configure or speak.
- Check model licences before shipping; Piper runtime is GPL-3.0.
- A number in the docs needs a saved measurement.
