<div align="center">

# BP · Live Speech Translation

**Local-first speech translation · modular engines · experimental audience routing.**

Connect speech recognition, translation and speech synthesis; deliver captions and audio through a browser.

[**Watch demo**](https://www.youtube.com/watch?v=MvxVdjCIrx8) · [**Product site**](https://brusnyak.github.io/bp/) · [**Architecture**](#architecture) · [**Results & data**](#results--data)

![CI](https://img.shields.io/github/actions/workflow/status/brusnyak/bp/ci.yml?style=flat-square&label=CI)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-333?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)

![Watch the BP demo: live speech translated to audio and captions](documentation/visuals/readme-demo-card.svg)](https://www.youtube.com/watch?v=MvxVdjCIrx8)
*Recorded demo: live speech translation. Click the image to watch on YouTube.*

</div>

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

**Room mode · Kaggle T4** · EN speaker → DE/SK/FR listeners, streaming STT. Median speaker lag measured after each speech segment ends; cold = first room (model load + speaker-embedding compute), warm = second room run immediately after (GPU + embedding hot). Filled from `room_test_t4_log.json` / `room_test_t4_v3.json` after the Phase 4 Kaggle run.

**Important — v25 was caption-only, not a real voice-clone test.** XTTS v2 failed to load on Kaggle T4 (`EOF when reading a line` — coqui-tts license prompt on a non-interactive kernel), so TTS fell back to caption-only for all phrases. The lag numbers below reflect **captions only, no audio, no voice clone**; they are not accurate for a cloned-voice pipeline. The bidirectional en↔cs test with your real voice clone is the Phase 4 follow-up (job.py v26+, `COQUI_TOS_AGREED=1` to bypass the license prompt).

| Config | STT engine | TTS engine | Cold first-caption s | Warm median lag s | Warm p90 lag s | Server errors | Every listener gets every caption |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| room3 (de,sk,fr) | nemotron_streaming | xtts | 1.09* | 0.34* | 1.08* | 63* | not measured |
| room12 (4× de,sk,fr) | nemotron_streaming | xtts | — | — | — | — | not run |
\* Caption-only (XTTS v2 did not load): no audio, no voice clone. Numbers are STT+MT caption lag, not real speaker lag with a cloned voice. Acceptance core (≤ ~2 s median speaker lag with 3 languages) is **not valid** for v25; "zero errors" and "every listener gets every caption" were not satisfied. A real-clone bidirectional en↔cs run is pending on Kaggle T4.

Per-language lag breakdown is in each run's `room_parts_median_s` (queue / mt / tts / send), attributed by `ROOMPARTS stt_engine=<engine>` so every millisecond is traceable to the engine that produced it. Acceptance: steady-state speaker lag ≤ ~2 s median with 3 languages (down from 5.64–7.31 s with Whisper STT + Piper TTS), zero errors, every listener gets every caption. Prior runs did not record the STT engine in the log; this run does.

**Known gaps:** real-speech accuracy differs substantially from clean replay; room-mode T4 experiments reached **4.0–7.31 s** median speaker lag under tested configurations and have no real-device listener validation. See the [evidence audit](AUDIT_EVIDENCE_ROUTES_2026-11-19.md) before claiming production-grade multilingual performance.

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
