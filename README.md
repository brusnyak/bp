<div align="center">

# BP · Live Speech Translation

**Local-first speech translation · modular engines · experimental audience routing.**

Connect speech recognition, translation and speech synthesis; deliver captions and audio through a browser.

[**Watch demo**](https://www.youtube.com/watch?v=MvxVdjCIrx8) · [**Product site**](https://brusnyak.github.io/bp/) · [**Architecture**](#architecture) · [**Results & data**](#results--data)

![CI](https://img.shields.io/github/actions/workflow/status/brusnyak/bp/ci.yml?style=flat-square&label=CI)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-333?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)

[![Watch the BP demo: live speech translated to audio and captions](documentation/visuals/readme-demo-card.svg)](https://www.youtube.com/watch?v=MvxVdjCIrx8)
*Recorded demo: live speech translation. Click the image to watch on YouTube.*

</div>

## The live page

![The Live page translating English speech to Slovak, captions on both sides](documentation/demo/live-page-run-2026-12-15.png)

*Real run, 2026-12-15: a recorded English clip played through the Live page's microphone path, translated to Slovak with streamed speech in a cloned voice. Run it yourself with **`make quickstart`** or follow **[documentation/DEMO.md](documentation/DEMO.md)**.*

## Voices, providers and API

**Continuing the project? Start with [documentation/HANDOFF.md](documentation/HANDOFF.md).** A cloned voice that fits a 16 GB Mac: [Zonos3-Mini saved voice](documentation/ZONOS3.md).

| Route | Voice | Needs |
| :--- | :--- | :--- |
| Local (default) | Generic Piper voice per language, Slovak and Czech included | nothing, runs offline |
| Cloud clone, free | Your voice, cloned from a short clip, streamed (`openrouter_tts_api`, Fish Audio S3 Pro free) | `OPENROUTER_API_KEY` |
| Cloud clone, direct | Same model on Fish Audio's own API (`fish_speech_api`), saved voice made once from your clip | `FISH_API_KEY` or `FISHAUDIO_API_KEY` |

Measured 2026-12-15 on a MacBook (CPU): Slovak, Czech and English output in a cloned voice, **about 1.6 to 2.1 s from the end of a phrase to the first audio** (recognition 0.4 to 1.2 s, translation under 0.1 s, speech first chunk 0.9 to 1.0 s). Details and texts: [documentation/demo/LIVE_RUN_2026-12-15.md](documentation/demo/LIVE_RUN_2026-12-15.md). For better recognition on English and Czech use `PRESET=mac-accurate` (Whisper small, whole phrases, about 0.5 s slower).

Drive it from any program with the public API only: `python examples/translate_file.py in.wav --source en --target sk --tts openrouter_tts_api --voice my_voice.wav` ([guide](documentation/INTEGRATION.md)).

## Capabilities

| **Orchestrate models** | **Translate live** | **Connect audiences** |
| :--- | :--- | :--- |
| Configure STT, MT and TTS engines by route and hardware | Stream captions and generated speech; route audio into meeting software | Share room links/QR codes; multi-listener mode is **experimental** |

## Architecture

```mermaid
flowchart TB
    IN["Browser mic / audio source"] --> IO["Session · WebSocket · VAD · buffer"]
    IO --> ROUTE{"Execution strategy"}
    REG["Engine registry · profiles · language packs"] -. "select / configure" .-> ROUTE

    subgraph MOD["Modular route · implemented"]
        direction LR
        STT["STT"] --> MT["MT"] --> TTS["TTS"]
    end
    subgraph UNI["Unified speech-to-speech · planned"]
        S2S["S2S model adapter"]
    end

    ROUTE --> STT
    ROUTE -. "adapter not implemented" .-> S2S
    MT --> TXT["Translated captions"]
    TTS --> AUDIO["Translated audio"]
    S2S -.-> AUDIO
    S2S -. "only if model supplies text" .-> TXT

    STT -.-> ROOM["Room fan-out · experimental"]
    ROOM -.-> PER["Per-language MT + TTS"]
    PER -.-> USERS["Listener captions / audio"]

    classDef source fill:#DCEBFF,stroke:#3B73BD,color:#17345E
    classDef control fill:#EEE4FF,stroke:#8B5CC3,color:#402268
    classDef active fill:#DCF4E5,stroke:#399363,color:#154C32
    classDef future fill:#FFF0CC,stroke:#C79535,color:#704400
    classDef output fill:#FCE4EB,stroke:#C55479,color:#67233B

    class IN,IO source
    class ROUTE,REG control
    class STT,MT,TTS active
    class S2S future
    class TXT,AUDIO,ROOM,PER,USERS output
```

**Execution:** [streaming pipeline](backend/streaming/pipeline.py) · [model registry](backend/registry.py) · [room delivery](backend/room.py) · [API](documentation/INTEGRATION.md). BP routes **third-party engines**; it is not itself a foundation model.

**Status:** modular STT → MT → TTS is implemented. Room fan-out is experimental. Unified S2S is an **integration target**, not a working live adapter; model-dependent captions and voice identity are not guaranteed. [More detail](documentation/technical_report.md).

## Quick start

**Requirements:** Git, Python 3.11 or 3.12, ffmpeg, and internet/disk space for first-time dependency and model downloads.

```bash
git clone https://github.com/brusnyak/bp.git
cd bp
```

Pick **one** hardware profile:

| Hardware | Setup | Start |
| :--- | :--- | :--- |
| Apple Silicon (macOS) | `python scripts/setup.py --profile mac` | `python scripts/run.py --profile mac` |
| NVIDIA CUDA (Windows/Linux) | `python scripts/setup.py --profile nvidia` | `python scripts/run.py --profile nvidia` |
| CPU (Windows/macOS/Linux) | `python scripts/setup.py --profile cpu` | `python scripts/run.py --profile cpu` |

Setup creates `.venv`, downloads model assets and runs a self-test; the separate launcher loads the corresponding `presets/<profile>.env` on all three operating systems. Use `python3.11` instead of `python` where required. Add `--langs cs,sk,de` to setup to choose language packs (default: `de,sk,cs`; other available packs: `fr,pl`).

Open **http://localhost:8000** in **Chrome or Edge**. Choose your speech route and devices, test your microphone, use headphones and start translating. GPU setup, route latency and model availability are hardware-dependent; this table is **not** a claim of tested fresh installs for every combination.

[Language coverage](documentation/LANGUAGES.md) · [Send audio to a call / room](documentation/INTEGRATION.md) · [Known limitations](documentation/ROUTE_LIMITS_2026-11-17.md)

## Results & data

**Measured routes** · latency is measured *after a speech segment ends*, not word-to-word translation delay.

| Route | Test & hardware | Median lag | p90 | Recognition WER |
| :--- | :--- | ---: | ---: | ---: |
| Spoken → target | Generated 60 s replay · M1 Pro, MLX | **0.79 s** | 1.39 s | 5.2% |
| Spoken → target | Real recorded speech · T4, Whisper agree 1.0 s | 1.89 s | 3.10 s | 23.0% |
| Spoken → target | Real recorded speech · T4, Whisper agree 1.0 s | 1.56 s | 2.55 s | 21.3% |

**Multilingual recognition** · offline FLEURS, Kaggle T4, 60 clips per language. WER ↓ (not full live-route performance).

| EN | DE | FR | PL | CS | SK |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4.5% | 4.8% | 5.0% | 7.7% | 11.6% | 6.5% |

**Room mode · Kaggle T4** · EN speaker → DE/SK/FR/CS listeners, streaming STT + OmniVoice TTS (zero-shot voice clone, `num_step=12`). Filled from `scripts/gpu_bench/kaggle_room_mode/` after the completed Kaggle T4 runs. XTTS v2 was tested across six kernel versions and **dropped** — `inference_stream()` and `inference()` both crash (`past_key_values None`), a hard 400-token cap forces sentence chunking with gaps, RTF ~0.46, and Coqui CPML is non-commercial; `COQUI_TOS_AGREED=1` passes the predicate but does not fix the crash. OmniVoice (`k2-fsa/OmniVoice`, Apache-2.0) replaced it: bidirectional en↔cs with real voice clone is complete, per-fragment input→output ~1 s, and every direction in the multi-language matrix (EN/CS/DE/FR) runs end to end.

| Config | STT engine | TTS engine | First audio per fragment | Per-fragment latency | Voice clone | Server errors |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| stream demo EN→CS | faster-whisper large-v3-turbo | omnivoice | 0.842 s | **1.62 s** | yes (EN clone) | 0 |
| stream demo CS→EN | faster-whisper large-v3-turbo | omnivoice | 1.074 s | **1.07 s** | default EN voice | 0 |
| room mode sequential EN→CS | faster-whisper large-v3-turbo | omnivoice | — | 20.07 s E2E batch | yes | — |
| room mode sequential CS→EN | faster-whisper large-v3-turbo | omnivoice | — | 22.66 s E2E batch | no | — |
| room mode concurrent (4 speakers) | faster-whisper large-v3-turbo | omnivoice | — | 85.43 s wall (serial TTS lock) | mixed | — |

\* Room mode serializes one TTS call at a time (single OmniVoice worker on one T4), so ~4 continuous speakers saturate it; more participants need a TTS pool or a faster GPU. Per-fragment (single speaker) streaming is ~1 s and is the measured near-real-time path.

Per-language lag breakdown is in each run's `room_parts_median_s` (queue / mt / tts / send), attributed by `ROOMPARTS stt_engine=<engine>` so every millisecond is traceable to the engine that produced it. Acceptance: steady-state speaker lag ≤ ~2 s median with 3 languages (down from 5.64–7.31 s with Whisper STT + Piper TTS), zero errors, every listener gets every caption.

**Known gaps:** real-speech accuracy differs substantially from clean replay; room-mode T4 experiments reached **4.0–7.31 s** median speaker lag under older Whisper+Piper configurations and have no real-device listener validation. Slovak *spoken input* runs on a Slovak fine-tuned Whisper; on a 25 s real recording (2026-12-15) it was understandable but with errors, and its error rate is above the project's 0.2 gate on real speech, so treat it as a demonstration, not production accuracy. Czech and English recognition is clearly better with `PRESET=mac-accurate`. Do not claim production-grade multilingual performance without measuring your own speakers.

## Licences & deployment

**BP repository code is MIT; that does not relicense third-party engines, model weights, voices or data.** BP selects and invokes local dependencies and downloads some through its setup scripts. The application is an orchestrator, but *being a middle layer does not automatically remove distribution, attribution, commercial-use, or copyleft obligations*.

- **Default stack:** Whisper / faster-whisper or MLX, Opus-MT and Piper, depending on profile and language. Piper's runtime is GPL-3.0-or-later; voice weights and translation checkpoints have their **own** terms.
- **Optional models:** some are non-commercial, unknown-licence, experimental, or declared-only. The current engine registry **warns rather than blocks** selection of non-commercial/unknown licences; it is **not** a legal-compliance gate.
- **Distribution:** first-party code licence and third-party obligations must be reviewed separately before distributing a bundle or using models commercially. Model downloads, local inference and deployment are not interchangeable licensing cases.

[Third-party NOTICE](NOTICE.md) · [Licence inventory (verify current model cards)](documentation/LICENSE_INVENTORY_2026-11-06.md) · [Registry metadata](backend/registry.py)

<details>
<summary><b>Developer commands and limitations</b></summary>

```bash
python scripts/setup.py --dev --profile cpu
python scripts/check_readme_claims.py
python scripts/check_public_tree.py
# POSIX shell / Make environment:
make test
```

Run tests through the virtualenv Python on Windows (see [CI](.github/workflows/ci.yml)). Model choice and language coverage are not guaranteed by registry entries alone. Room mode requires real-model and real-listener validation. For shared use, define access, consent and data-retention policies.

</details>

---

<sub>Created by [Yegor Brusnyak](https://github.com/brusnyak) · [MIT code licence](LICENSE)</sub>
