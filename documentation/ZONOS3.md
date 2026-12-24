# Zonos3-Mini voice (saved-voice mode)

A cloned voice that fits a 16 GB Apple Silicon Mac. Opt-in; Piper is still the default.

## Set up

```bash
# 1. Runtime (Zyphra's repo, MIT). Follow servers/mlx/README.md there.
git clone https://github.com/Zyphra/ZONOS3-Mini && cd ZONOS3-Mini
uv sync --locked --package zonos3-mlx

# 2. Put these under $ZONOS3_HOME (default ~/.cache/bp-zonos):
#    venv/     the Python environment with zonos3_mlx
#    models/   backbone-ptq.gguf  zac-keep2.gguf  spk-encoder.gguf  (Apache-2.0)
#    from https://huggingface.co/Zyphra/ZONOS3-Mini/tree/main/gguf

# 3. In this repo
scripts/zonos3_serve.sh                     # 127.0.0.1:1919
BP_TTS_ENGINE=zonos3 .venv/bin/python app.py
```

One-command install is **not built yet**, and these steps have not been run from a clean machine.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `ZONOS3_HOME` | `~/.cache/bp-zonos` | Where `venv/` and `models/` live |
| `ZONOS3_URL` | `http://127.0.0.1:1919` | Server the gateway calls |
| `ZONOS3_BATCH` | `1` | Sentences generated at once; raise for rooms |


The speaker's clip becomes a 192-number file in `cache/zonos3_voices/`, made once.
If the server is down, Piper speaks instead and a warning is logged.

## Measured (M1 Pro 16 GB, 2026-12-24)

| Run | Peak memory | Swap | First audible audio | Real-time factor |
|---|---|---|---|---|
| 10 min, 4 slots, 892 requests | 4.25 GB | 0 | p50 0.24 s plus silence in the audio | p95 0.21 |
| 3 min, 1 slot, 296 requests | 3.93 GB | not sampled | p50 0.24 s, silence trimmed | p50 0.16 |
| Raw-reference cloning, for comparison | 12.4 GB | used | first call 19-35 s | about 0.13 warm |

The two runs differ in length, so the 0.3 GB gap is indicative only.
Word error rate (Whisper small, one passage per language), saved voice / raw reference:
Slovak 0.21 / 0.16, Czech 0.11 / 0.14, English 0.00 / 0.00. Too few to rank the two.
By ear, saved voice was accepted.

Short sentences, one at a time, saved voice at default pace (18 sentences): mean word error rate Slovak 0.28,
Czech 0.22, English 0.02. Only 1 of 6 was exact in Slovak and in Czech; many differences are accent marks or one
word. Listen before relying on it for those languages. One very short Slovak phrase gained an extra trailing sound.

A fixed `speaking_rate` condition is deliberately not exposed: at 18, short phrases lost words.

## Limits

- Not measured with speech recognition and translation loaded, or during a real call.
- The runtime normalises numbers and abbreviations for only some languages; Slovak and Czech pass through as written.
- Ideas to cut memory further, none tried: smaller backbone quantisation, an MLX cache limit, unloading the speaker encoder after setup.
