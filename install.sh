#!/usr/bin/env bash
# One-command install for macOS and Linux:
#   curl -fsSLO https://raw.githubusercontent.com/brusnyak/bp/main/install.sh && bash install.sh
# Safe to run again. Extra arguments go to `bp setup` (for example --langs de,sk,cs).
set -euo pipefail

BP_REPO="${BP_REPO:-https://github.com/brusnyak/bp.git}"
BP_HOME="${BP_HOME:-$HOME/.bp}"
BP_BIN="${BP_BIN:-$HOME/.local/bin}"

for tool in git python3; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. Install it, then run this again."; exit 1; }
done
if ! command -v ffmpeg >/dev/null; then
  echo "Note: ffmpeg not found. Live translation works without it; uploading your own voice clip may not."
  echo "      macOS: brew install ffmpeg    Ubuntu/Debian: sudo apt install ffmpeg"
fi

if [ -d "$BP_HOME/.git" ]; then
  git -C "$BP_HOME" pull --ff-only
elif [ -d "$BP_HOME" ] && [ -n "$(ls -A "$BP_HOME")" ]; then
  echo "$BP_HOME exists and is not a BP checkout. Set BP_HOME to another folder."; exit 1
else
  git clone "$BP_REPO" "$BP_HOME"
fi

python3 "$BP_HOME/scripts/bp_cli.py" setup "$@"

mkdir -p "$BP_BIN"
printf '#!/bin/sh\nexec python3 "%s/scripts/bp_cli.py" "$@"\n' "$BP_HOME" > "$BP_BIN/bp"
chmod +x "$BP_BIN/bp"
case ":$PATH:" in
  *":$BP_BIN:"*) ;;
  *) echo "Add this line to your shell profile:  export PATH=\"$BP_BIN:\$PATH\"" ;;
esac

echo "Installed. From any folder: bp (start), bp stop, bp update."
if [ "${BP_NO_START:-}" != "1" ]; then "$BP_BIN/bp" start; fi
