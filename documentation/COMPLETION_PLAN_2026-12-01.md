# BP completion plan — shippable & complete (2026-12-01)

**Goal:** flag the project ready, then only documentation + thesis work remains.
**Constraint:** heavy model downloads + GPU inference run on Kaggle T4, NOT the Mac. The Mac stays on light unit/integration tests and presets that substitute Piper for OmniVoice. Final verification = remote (Kaggle) + UI steps only.
**Method:** measure seven times, cut once — research and prepare everything, then execute once and correctly. Linux fresh-install retest runs in parallel with the Kaggle package.

## Where things stand (verified this session)

  - Backend suite `make test`: 227 passed, 5 skipped (skips = missing fixture audio, correct).
  - UI playback test: 7/7 pass. Room/streaming/crossfade/prosody: 74 passed.
  - Ship check `scripts/check_public_tree.py`: exit 0 (no private-project framing).
  - Ship check `npx ai-shipcheck .`: **score 96/100, 0 high-severity findings** (was 88/100 with 6 high). All 6 `innerHTML` → `textContent`/DOM API fixes applied.
- Stale tests fixed: `test/guest_session_tests.py` (expiry `720`h not `7200`), `test/strategy_tests.py` (default `agree` not `phrase`).
- `backend/config/auto_config.json` test side-effect reverted.
- README + STATUS.md + `presets/mac-room.env` updated: XTTS dropped, OmniVoice completed on Kaggle T4.
- New: `documentation/COMPLETION_PLAN_2026-12-01.md` (this file).

## XTTS → OmniVoice decision (final)

XTTS v2 tested on Kaggle T4 across 6 kernels: `inference_stream()` and `inference()` both crash, 400-token cap, RTF ~0.46, non-commercial → dropped. OmniVoice (`k2-fsa/OmniVoice`, Apache-2.0) is the Kaggle T4 TTS engine; bidirectional en↔cs real-clone run complete; per-fragment input→output ~1 s; zero server errors. Mac keeps Piper (OmniVoice RTF ~0.8–1 on MPS = GPU-only).

## Kaggle kernels (confirmed IDs)

| Kernel | URL | Status |
|--------|-----|--------|
| `bp-stream-demo-v2-t4` | `kaggle.com/code/yegorby/bp-stream-demo-v2-t4` | complete |
| `bp-room-mode-t4` | `kaggle.com/code/yegorby/bp-room-mode-t4` | complete |
| `bp-multi-language-t4` | `kaggle.com/code/yegorby/bp-multi-language-t4` | complete |

## Kaggle work package (heavy, off the Mac; Python 3.11, `uv venv`, `torch==2.8.0` cu128, `transformers>=4.57,<5`, `omnivoice`, `faster-whisper`, `coqui-tts==0.28.0`)

- **K1.** Rerun `bp-room-mode-t4` and consolidate v2/v3 room-test receipts (`room_test_t4_log.json`, `room_test_t4_v3.json`) into one final receipt; record the STT engine; update STATUS.md so "integrated into live translation" is defensible.
- **K2.** Run the room-mode UI end-to-end on Kaggle: speaker creates room, listeners join by link/QR, verify no slow-listener stall and pair-unavailable handling.
- **K3.** Verify OmniVoice + faster-whisper fit one T4 together (not yet measured).
- **K4.** Confirm Slovak spoken input stays dropped (CS used instead); OmniVoice handles CS/SK as targets.

## Clarification on the 20 / 22 / 85 second room-mode numbers

Those are **burst-in / burst-out batch E2E times** for whole files on one T4 with a single serialized OmniVoice worker, not per-fragment live latency:
- Sequential EN→CS: 20.07 s E2E batch (~60 s of audio → ~20 s total processing)
- Sequential CS→EN: 22.66 s E2E batch
- Concurrent 4 speakers: 85.43 s wall (single TTS call at a time → serial TTS lock saturates at ~4 continuous speakers)

The measured **near-real-time per-fragment path** is ~1 s input→output (first TTS chunk 0.842 s EN→CS, 1.074 s CS→EN). Document this distinction explicitly so the numbers don't read as "crazy latency."

## Mac work package (light, no GPU overload)

- **M1.** Keep presets on Piper for TTS (done: `mac-room.env` updated).
- **M2.** Run the safe local suite (`make test`) before any commit — already green.
- **M3.** No model downloads or heavy GPU runs on this Mac.

## Remaining work (expanded from the 8 STATUS.md points)

| # | Remaining item | Where it runs | Exit criteria |
|---|----------------|---------------|---------------|
| 1 | **Real-model room test w/ listeners** (3 & 12 listeners, 3 languages) | Kaggle T4 (K1) + UI listener page | Numbers in receipt; no stalls |
| 2 | **Listener joins via link/QR, no login** | UI `ui/listen/listen.html` + real phone | Join by guest token works on a phone |
| 3 | **Speaker page creates room (code/link/QR)** | UI speaker page + Kaggle (K2) | Room created, QR/link shown |
| 4 | **Room freed on disconnect; anti-guessing/anti-cross-publish** | `backend/room.py` + Kaggle sockets | `test/room_tests.py` green; real sockets |
| 5 | **Slow listener doesn't delay others** | `backend/room.py` + Kaggle (K2) | `BP_ROOM_SEND_TIMEOUT_S` default 3 s; slow listener dropped |
| 6 | **Listener told when language pair unavailable** | listener side + Kaggle (K2) | `pair_unavailable` tested; speaker told refused listeners |
| 7 | **LAN run for real phones** | `BP_HOST=0.0.0.0` + Kaggle/remote | Page warns on loopback-only; plain HTTP on Wi-Fi |
| 8 | **Fresh install passes Linux, then Windows** | clean box (not Mac), **parallel with Kaggle** | `make install` + `make test` green |

## Ship check (`npx ai-shipcheck .`) — 6 high-severity findings block shipping

Score: 88/100. Weakest category: Security 69/100.

**High (6) — all `security/dangerous-html`: `innerHTML` used without a visible sanitiser.**
| File | Line | Code | Notes |
|------|------|------|-------|
| `ui/i18n/i18n.js` | 86 | `el.innerHTML = tr || el.dataset.en || en;` | Translation engine: reads element's own `innerHTML` as English source, looks up `tr` from dictionary, writes back. Dictionary content is not user-controlled, but the mechanism writes HTML. |
| `ui/live-speech/live-script.js` | 92 | `audioOutputSelect.innerHTML = '<option value="">...</option>';` | Static string literal. Safe but flagged. |
| `ui/models/models.js` | 85 | `item.innerHTML = '<span...>' + escapeHtml(...) + ...` | Values escaped with `escapeHtml`. Hardware/translation data, not user-controlled. Flagged. |
| `ui/models/models.js` | 186 | `list.innerHTML = '<div class="empty">' + t(...) + '</div>'` | Static + translated string. Flagged. |
| `ui/models/models.js` | 197 | `row.innerHTML = '<div class="model-head">...</div>...'` | Escaped model data from `state.models`. Flagged. |
| `ui/voice-lab/lab.js` | 802 | `list.innerHTML = ""` | Just clears the list. Zero HTML parsed. Flagged. |

**Fix approach per check:** use `textContent` for text, or sanitise with DOMPurify. For static strings and clears, switch to DOM API (`replaceChildren`, `textContent`, `appendChild`). For i18n translation engine, either sanitise the looked-up translation or confirm dictionary content is trustworthy and document it.

**Medium (13):** empty catch blocks (swallowed errors), unhandled promise chains, CI missing test/build steps. Logged but not high-severity blockers.

**Exit criteria:** `npx ai-shipcheck .` reports 0 high-severity findings before push (F4).

## Benchmarks (deferred per owner)

Drafting `BENCHMARKS.md` entries is held off ("better not just yet"). When drafted, include the burst-in/burst-out clarification above so the 20/22/85s numbers aren't misread as live latency.

1. **Research & prepare** — done: Kaggle IDs confirmed, completion plan written, docs/presets/tests fixed, ship check run.
2. **Fix the 6 high-severity `innerHTML` findings** — done: all converted to `textContent`/DOM API; `npx ai-shipcheck .` now 96/100, 0 high-severity.
3. **Kaggle package K1–K4** (off Mac) — runs while Linux fresh-install retest (point 8) is attempted in parallel.
4. **Final verification F1–F3:** real listeners / phone LAN / site republish.
5. **Push (F4)** — needs your explicit yes. No push without it.

Then the project is flagged ready; only documentation and thesis remain.

## Questions/suggestions

- Do you want me to fix the 6 `innerHTML` findings now (switch to `textContent`/DOM API), or hold until after the Kaggle package?
- Do you want me to draft the `BENCHMARKS.md` entries now (with burst-in/burst-out clarification), or keep them deferred?
- The fresh-install Linux retest (point 8) — any specific clean-box constraints or image you want used?
- Confirm no push until you say yes; I'll hold F4 until then.
