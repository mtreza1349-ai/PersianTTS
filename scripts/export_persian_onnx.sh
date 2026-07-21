#!/usr/bin/env bash
# Export Chatterbox with Persian T3 weights to ONNX using VladOS conversion scripts.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$ROOT/.venv"
T3="$ROOT/models/Chatterbox-TTS-Persian-Farsi/t3_fa.safetensors"
OUT="$ROOT/export/chatterbox_fa_onnx"
SCRIPTS="$ROOT/third_party/onnx_conversion_scripts"

if [[ ! -f "$T3" ]]; then
  echo "Missing $T3"
  exit 1
fi

mkdir -p "$ROOT/third_party" "$OUT"
if [[ ! -d "$SCRIPTS" ]]; then
  git clone --depth 1 https://github.com/VladOS95-cyber/onnx_conversion_scripts.git "$SCRIPTS"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python - <<PY
"""Load multilingual Chatterbox, inject Persian T3, then follow repo export docs."""
from pathlib import Path
import torch
from safetensors.torch import load_file

root = Path("$ROOT")
t3_path = Path("$T3")
print("Loading ChatterboxMultilingualTTS...")
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
state = load_file(str(t3_path), device="cpu")
missing, unexpected = model.t3.load_state_dict(state, strict=False)
print("T3 loaded", "missing", len(missing), "unexpected", len(unexpected))
# Persist a combined checkpoint the export scripts can consume if needed.
ckpt = root / "export" / "chatterbox_fa_t3_injected.pt"
ckpt.parent.mkdir(parents=True, exist_ok=True)
torch.save({"t3": model.t3.state_dict()}, ckpt)
print("Wrote", ckpt)
print("Next: run the VladOS chatterbox export against this loaded model.")
print("See:", root / "third_party/onnx_conversion_scripts/chatterbox")
PY

echo "Prepared Persian-injected checkpoint."
echo "Open $SCRIPTS/chatterbox and run their export, pointing at the injected weights."
echo "Copy resulting onnx/ + default_voice.wav into $OUT"
