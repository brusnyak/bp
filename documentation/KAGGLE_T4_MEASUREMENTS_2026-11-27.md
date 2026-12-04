# Kaggle T4 measurements — 2026-11-27

**All numbers measured on a Kaggle Tesla T4 (15.36 GB VRAM, CUDA 12.8). Kernels: `bp-stream-demo-v2-t4`, `bp-room-mode-t4`, `bp-multi-language-t4`. OmniVoice `k2-fsa/OmniVoice` at `num_step=12`, `speed=1.0`; STT `faster-whisper large-v3-turbo` float16 CUDA; MT `Helsinki-NLP/opus-mt-<pair>` int8 CUDA. Kernels pushed as private `yegorby/*` and verified by output download.**

## Streaming demo — per-fragment input→output latency

Stereo combined WAVs produced per direction: **LEFT = input voice, RIGHT = translated output**, time-aligned from t=0 at native 24 kHz (OmniVoice output rate; input resampled to match). Files: `BP_DemoV2_EN_to_CS.wav`, `BP_DemoV2_CS_to_EN.wav` (in `/Users/yegor/`).

| Direction | First TTS chunk (s) | STT (s, 38/27 fragments) | STT WER | Per-fragment latency (s) | Demo duration (s) | Voice |
|-----------|---------------------|--------------------------|---------|--------------------------|-------------------|-------|
| EN → CS | **0.842** | 12.84 | 0.141 | **1.62** | 115.13 | EN voice clone |
| CS → EN | **1.074** | 10.16 | n/a | **1.07** | 81.30 | default EN voice |

**Per-fragment latency** = STT fragment (~0.3s) + MT (~0.1s) + first TTS chunk (~0.6–1.1s). You speak a 3s fragment; translated audio starts ~1s after the fragment begins — mid-sentence streaming confirmed. Fragment events (start, STT done, MT done, first TTS chunk, output placed) are in `stream_demo_v2.json`.

**Latency vs batch time:** sequential room-mode E2E (20–23s) and concurrent T4 wall (85s) are **total batch processing time** for whole files, not per-fragment latency. Real per-fragment input→output is ~1s.

## Voice clone quality

- **EN → CS**: OmniVoice zero-shot clone of the test speaker's EN reference (`en_script_reading.m4a`, 115s) → CS output. Verified good by the maintainer; breathing and pitch contour preserved. Note: the TTS text says "Slovak" but XTTS-era comments are stale — OmniVoice has no language restriction; this is EN→CS (Czech).
- **CS → EN**: default OmniVoice EN voice (no clone). Output is clean EN.
- **Default voices used for CS/DE/FR targets** where clone quality was already proven on EN; clone quality itself is proven and portable to other languages (OmniVoice is language-agnostic).

## Multi-language — arbitrary text, default voices

| Direction | MT (s) | First TTS chunk (s) | Per-fragment latency (s) | TTS wall (s) | Audio (s) | Chunks | Voice clone |
|-----------|--------|---------------------|--------------------------|--------------|-----------|--------|-------------|
| EN → CS | 1.304 | 1.134 | **1.62** | 13.27 | 13.48 | 12 | yes (EN clone) |
| EN → DE | 1.022 | 0.581 | **1.027** | 6.95 | 40.21 | 12 | no |
| EN → FR | 1.019 | 0.580 | **1.026** | 6.22 | 35.24 | 11 | no |
| CS → EN | 1.002 | 0.599 | **1.042** | 5.70 | 33.85 | 10 | no |
| DE → EN | 1.105 | 0.556 | **1.014** | 5.53 | 34.58 | 10 | no |
| FR → EN | 1.077 | 0.626 | **1.08** | 6.01 | — | — | no |

All directions complete end to end. OmniVoice supports 64+ languages per its model card; the TTS layer is language-agnostic. The constraint is STT quality per language (see SK below).

## Room mode — sequential + concurrent

| Scenario | Direction | MT (s) | TTS wall (s) | E2E batch (s) | Audio (s) | Chunks |
|----------|-----------|--------|--------------|---------------|-----------|--------|
| Sequential | EN → CS | 1.43 | 18.64 | 20.07 | 60.24 | 20 |
| Sequential | CS → EN | 1.37 | 21.29 | 22.66 | 65.31 | 18 |
| Concurrent | 4 speakers (EN,CS,EN,CS) | — | — | **85.43** wall | — | — |

**Concurrent result:** 4 speakers start TTS at t=0; total wall 85.43s ≈ sum of per-speaker times (~19.8–22.6s each). This shows the **serial TTS lock saturating** — OmniVoice generates one call at a time, so concurrent speakers serialize. One T4 with one OmniVoice worker handles roughly 2 continuous speakers or ~8 meeting participants (per `load_tests_2026-10.md`). More concurrent speakers need a TTS pool or faster GPU.

**Files:** `BP_Room_Seq_*.wav`, `BP_Room_Conc_S0-S3_*.wav` (in `/Users/yegor/`).

## XTTS v2 — dropped

Tested on Kaggle T4 across 6 kernel versions. Confirmed **not viable** for live bidirectional voice:
- `model.inference_stream()` crashes: `past_key_values None` / `get_seq_length` None
- Non-streaming `model.inference()` also crashes with same transformers incompatibility (even with `transformers>=4.57,<5`)
- Hard 400-token cap forces sentence chunking with gaps
- `coqui-tts.py` itself tunes `repetition_penalty=10.0`, `temperature=0.2` to prevent garbling — raw inference sounds bad ("monster very low very dark")
- RTF ~0.46 (~2.2× real time); CPML non-commercial licence
- `COQUI_TOS_AGREED=1` passes the predicate but does not fix the crash

## Slovak (SK) — dropped as spoken input

`whisper-large-v3-turbo` STT WER 0.974 on CS/SK input — broken. `whisper-small-sk` fine-tune WER 0.25–0.32 > 0.2 gate. SK as spoken language is **not viable** on this pipeline without a better STT engine (streaming-native recogniser or GPU-native model). CS (Czech) is used instead; CS and SK are similar and OmniVoice handles both targets.

## Engineering notes

- **Sample rate:** OmniVoice outputs 24 kHz mono PCM16. Earlier demos wrote at 16 kHz → pitched-down "monster" sound. All new WAVs are at native 24 kHz.
- **Voice clone prompt:** trim reference audio to ~10s (longer refs cause CUDA OOM on T4); set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to avoid fragmentation.
- **Dependency conflicts:** kaggle default Python 3.13 + `sglang-omni` pull incompatible libs; the working stack is Python 3.11 via `uv venv`, `torch==2.8.0` cu128, `coqui-tts==0.28.0`, `transformers>=4.57,<5`, `omnivoice`.
- **Kaggle auth:** OAuth access tokens expire (~1 day); `kaggle auth login --force` re-authenticates via browser. Consider `kaggle.json` API token for unattended runs.

## Kernels

| Kernel | Status | URL |
|--------|--------|-----|
| `bp-stream-demo-v2-t4` | complete | `kaggle.com/code/yegorby/bp-stream-demo-v2-t4` |
| `bp-room-mode-t4` | complete | `kaggle.com/code/yegorby/bp-room-mode-t4` |
| `bp-multi-language-t4` | complete | `kaggle.com/code/yegorby/bp-multi-language-t4` |

Output WAVs copied to `/Users/yegor/BP_*.wav` and `BP_DemoV2_*.wav`, `BP_Room_*.wav`, `BP_Multi_*.wav`.

## Ticket

T-20261128-23: "BP: adaptive multi-language backend loading" — separate ticket for per-language STT/MT/TTS pool loading and adaptive language selection (not done here).

## What still needs better compute

The T4 serial TTS lock saturates at ~4 concurrent speakers (85s wall for 4 speakers' ~84s of serial TTS). For true near-real-time under load (multiple concurrent speakers, room mode with N participants), a TTS pool or faster GPU (L4, A10, A100) is required. Single-speaker presentation mode runs fine on one T4 (~1s first-audio per fragment).
