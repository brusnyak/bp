# Room mode — bidirectional multi-language (spec)

## Goal

A room where **N participants** can speak in **their own language**, and every participant hears everyone else **translated into their selected language**. Unlike Presentation mode (one speaker → many listeners), Room mode is fully bidirectional: anyone can speak, and each listener chooses their own output language.

## Three modes (clean naming)

| Mode | Purpose | Direction | State |
|------|---------|-----------|-------|
| **Live speech** | Single speaker configures mic/output/direction and translates mid-sentence | 1 → self | Built, verified |
| **Presentation** | One presenter → many listeners, each hears in their own language | 1 → N | Built, unit-tested; real-model E2E pending |
| **Room** | N participants ↔ N participants, each in their own language | N ↔ N | New — build per this spec |

## Constraints (non-negotiable)

- **No accounts.** Anonymous guest sessions only (POST /api/guest → short-lived token). No registration, login, password reset, or user DB.
- **No persistent user data.** Sessions are ephemeral; on disconnect the room state is cleared.
- **Local-first.** Runs on the operator's machine; accessed via `http://localhost:8000` or `http://<ip>:8000` on LAN. No cloud, no always-on deployment.
- **Fast language switching.** Changing your output language mid-room must take effect within a few fragments, not require a reload.
- **Auto language detection.** STT should detect the spoken language per fragment (Whisper supports this natively), so participants don't need to declare their input language.
- **Mac-first, T4-after.** Build and test on the Mac (MLX Whisper + CPU MT/TTS), then validate on T4 (faster-whisper + CUDA MT/TTS).

## Architecture additions (minimal, additive)

### Backend

1. **Room session model** — `backend/session_manager.py` already tracks `MeetingRoom`, `SpeakerIdentity`, `ListenerIdentity`. Extend `SpeakerIdentity` with `language` (auto-detected) and `ListenerIdentity` with `target_language`.
2. **Per-language STT pool** — instead of one STT model per session, pool STT models by detected language (`stt/<lang>`). When a speaker switches language, switch to that language's STT model from the pool.
3. **N×M MT matrix** — pre-warm common translation pairs at room start (e.g. en↔sk, en↔de, en↔cs). Use the existing CTranslate2 MT pool (`backend/main.py` already has `_model_pool` with LRU eviction).
4. **Per-listener TTS** — each listener's output is synthesized in their target language voice. Pool TTS engines by language.
5. **Audio mixing** — each listener receives a single mixed audio stream of all other speakers translated to their language. The backend mixes per-listener; no per-listener WebSocket audio duplication beyond what exists.
6. **Language-change event** — WebSocket message `language_changed` so all participants see who switched to what language.

### Frontend

1. **Room join page** — enter nickname + select your language, join by room code.
2. **Room view** — speaker tiles (one per active speaker, with language badge + audio level), transcript column (source text + your translation), language selector (change anytime), leave button.
3. **Language selector** — dropdown of installed languages; changing it re-routes your TTS output immediately.
4. **Auto language indicator** — show each speaker's detected language on their tile.

### Endpoints (additive, no breaking changes)

- `WS /ws/room?room=CODE&token=TOKEN` — bidirectional audio + transcript + language events (speaker + listener)
- `WS /ws/listen?room=CODE&lang=xx&token=TOKEN` — listener-only captions and translated audio
- `POST /api/room` — create a room (speaker side); returns room_id + listener link/QR
- `GET /api/room/{room_id}` — room status: listeners per language
- `POST /api/guest` — short-lived anonymous guest token
## Quality/latency targets

- STT language detection per fragment (Whisper native)
- MT+TTS per fragment < 1.5 s (same as Live speech targets)
- Language switch takes effect within ~2 fragments
- Median lag ≤ 3 s (per `NEAR_REALTIME_GOAL.md`)

## Testing plan

1. **Mac:** 2–3 participants, 2–3 languages, verify bidirectional translation + language switching
2. **T4:** Same with faster-whisper + CUDA, verify latency holds
3. **E2E:** Open speaker page in one browser tab, listener pages in others; confirm each hears others in their chosen language

## Not in scope (keep clean)

- User accounts / registration / login
- Persistent rooms or history
- Always-on deployment / custom domain / Cloudflare
- Voice cloning / personal voices (keep generic Piper)
