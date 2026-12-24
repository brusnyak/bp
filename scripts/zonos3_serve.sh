#!/bin/bash
# Start the local ZONOS3-Mini server in saved-voice mode (Apple Silicon, MLX).
# ZONOS3_HOME holds venv/ and models/ (see documentation/ZONOS3.md).
# The two reference encoders are left out on purpose: they cost about 8 GB of memory.
set -euo pipefail
HOME_DIR="${ZONOS3_HOME:-$HOME/.cache/bp-zonos}"
SERVE="$HOME_DIR/models-saved-voice"
mkdir -p "$SERVE"
for file in backbone-ptq.gguf zac-keep2.gguf spk-encoder.gguf; do
  [ -f "$HOME_DIR/models/$file" ] || { echo "missing $HOME_DIR/models/$file" >&2; exit 1; }
  ln -sf "$HOME_DIR/models/$file" "$SERVE/$file"
done
cd "$SERVE"
exec "$HOME_DIR/venv/bin/python" -m zonos3_mlx "$SERVE/backbone-ptq.gguf" \
  --host 127.0.0.1 --port "${ZONOS3_PORT:-1919}" --tts-default-voices-dir "" --batch "${ZONOS3_BATCH:-1}"
