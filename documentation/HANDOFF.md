# Start here (2026-12-24)

**Goal:** anyone opens the main page, sees what fits their computer, clicks, and is translating in a meeting.

## Works now

- Live pipeline: speech to text, translation, voice; browser UI in `ui/` using the Lingonberry & Navy minimalist design system (`DESIGN.md`).
- First-run device calibration & model console (`ui/models/models.html`): hardware detection (`GET /api/hardware`), recommended route planner (`GET /api/route/plan`), one-click model preparation + loopback self-test (`POST /api/pipeline/selftest`), virtual audio cable detection (BlackHole, VB-CABLE, PipeWire) with `setSinkId` chime routing check, and persistent calibration (`bp.deviceCalibration.v1`) so subsequent launches open straight into `ui/live-speech/live.html`.
- Audio capture & full-duplex control: 4th-order Butterworth anti-aliased `44.1/48 kHz -> 16 kHz` `AudioWorklet` (`audio-processor.js`, shared via `ui/shared/audio-capture.js`), `headphones` / `duck_during_tts` / `barge_in` FSM, adaptive queue speed-up (`SessionPlayback` 1.00–1.45x + RTF step-down), and cadence `pace_sync`.
- Multi-listener Presentation & Hybrid Room (`/ws/listen`, `/ws/room`, `ui/listen/listen.html`, `ui/room/room.html`): 1x STT per speech segment fan-out (`transcribeSpeechSegment`), explicit `flush` on mic stop, and sequential WebAudio playback scheduling.
- Pluggable engines and cloud providers (`backend/registry.py`, `backend/providers.py`, `POST /api/providers/{id}/test`).
- New: Zonos3 saved voice, opt-in ([ZONOS3.md](ZONOS3.md)), model & voice selection forwarded to providers, and `scripts/model_watch.py`.
- Thesis report (`documentation/thesis/BAKALARSKA_PRACA_FEI_STU.md`) with FEI STU formatting rules (`2.75/3.00 cm`, `1.25` LaTeX / `1.3` Word, STN ISO 690, AI usage appendix) and matching architecture diagrams in `documentation/visuals/`.

Check before any merge: `make test && make check-docs && make check-public && make check-ui`

## Do next, in order

### 1. Local Python & hardware verification on your target host
- Apply `documentation/patches/backend_adaptive_duplex.patch` to your local `backend/` checkout (see [patches/README.md](patches/README.md)).
- Verify one-click setup, loopback self-test, and virtual cable routing inside a real Zoom / Teams / Meet call at LHC FEI STU using Chrome/Edge (`setSinkId`).

### 2. Stay up to date
- Model watch exists and **finds** models: `python scripts/model_watch.py` (report: `cache/model_watch/report.md`).
- Weekly run is off; see `.github/workflows/model-watch.yml`.
- Remaining: verify a candidate automatically (license, sk/cs/en, memory, delay, word errors), compare with the current pick, offer the switch, keep a way back.

### 3. Fine-tune real-room video & acoustics
- Delay presenter camera via OBS Virtual Camera video delay filter when synced to translated speech in hybrid calls (needs room verification).
- Measure MOS listening ratings and real-room reverberation ($RT_{60}$) in LHC FEI STU against the `0.012` / `0.035` VAD/barge-in thresholds.

### 4. Final thesis export & defence slides
- Compile `documentation/thesis/BAKALARSKA_PRACA_FEI_STU.md` into your LaTeX template using Appendix A and the SVG figures in `documentation/visuals/`. Cite only saved receipts in `documentation/evidence/`.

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
