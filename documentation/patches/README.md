# Python FastAPI & Frontend Sync Guide (`brusnyak/bp` `main`)

Because the AI Studio live-preview sandbox runs on Node.js 22 without a Python interpreter or `.git` history, all frontend improvements in `ui/` and documentation in `documentation/` are written cleanly for direct reuse, while backend Python upgrades are provided here as small, self-contained patches for your local `brusnyak/bp` checkout.

## 1. Portable Frontend Files (Ready to Copy Directly to `main`)

Copy these updated/new files verbatim into your local `brusnyak/bp` checkout:

- `DESIGN.md`, `ui/tokens.css`, `ui/global-styles.css`, `ui/app.css`, `ui/site.css`, `ui/manifest.webmanifest` — unified Lingonberry (`#C41E3A`/`#FF7A8A`) & FEI Navy (`#0A1C4F`) design tokens and minimalist `1px` hairline layout
- `ui/live-speech/audio-processor.js` — 4th-order Butterworth anti-aliased 44.1/48 kHz → 16 kHz resampler + duplex attenuation gate
- `ui/shared/audio-capture.js` — shared 16 kHz capture module used by `ui/listen/listen.html` and `ui/room/room.html`
- `ui/shared/setup-state.js` — one-time per-device/per-processing-unit calibration store (`bp.deviceCalibration.v1`)
- `ui/models/models.html`, `ui/models/models.css`, `ui/models/models.js` — first-run Setup Wizard, saved-state hydration, virtual-cable detector & chime test, loopback self-test, and catalog/provider console
- `ui/home/home.html` — first-run gate (`Setup` on uncalibrated machine → straight to `Live` on calibrated launches; `?view=home` stays on Overview)
- `ui/live-speech/live.html`, `ui/live-speech/live-script.js`, `ui/live-speech/session-playback.js` — full-duplex `headphones` / `duck_during_tts` / `barge_in` control, cadence pace-sync toggle, Navy/Lingonberry PiP subtitles, and recalibration link
- `ui/listen/listen.html`, `ui/room/room.html` — sequential WebAudio scheduling (`nextPlayAt`), empty-state sync, and explicit `flush` emission on mic stop
- `ui/test-stt/test-stt.js` — native hardware sample-rate capture with `audio-processor.js` downsampling and authenticated guest-token `/ws` handshake
- `ui/extra/{about,cookies,faq,feedback,privacy,terms}.html` & `ui/sw.js` — synchronized footer navigation, exact `localStorage` key list (`lang`, `livePair`, `bp.*`), and updated SW cache (`hlas-shell-v28-lingonberry`)
- `documentation/thesis/BAKALARSKA_PRACA_FEI_STU.md` & `documentation/visuals/*.svg` — FEI STU Bachelor's thesis draft and diagrams

## 2. Applying Backend Python Upgrades Locally

Inspect and apply the patches documented in `documentation/patches/backend_adaptive_duplex.patch` to your local `backend/` tree (`backend/main.py`, `backend/prosody.py`, `backend/hardware.py`, `backend/tts/zonos3_tts.py`, `backend/tts/omni_tts.py`), then verify with your full local suite:

```bash
make test
make check-ui
make check-docs
make check-public
```
