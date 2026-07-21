#!/usr/bin/env python3
"""Local Persian TTS using Chatterbox multilingual + Thomcles T3 finetune."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchaudio as ta
from safetensors.torch import load_file as load_safetensors

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_T3 = ROOT / "models" / "Chatterbox-TTS-Persian-Farsi" / "t3_fa.safetensors"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--text",
        default="سلام! به آزمایش تبدیل متن به گفتار خوش آمدید.",
        help="Persian text to synthesize",
    )
    parser.add_argument("--t3", type=Path, default=DEFAULT_T3)
    parser.add_argument("--voice", type=Path, default=None, help="Optional reference WAV")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "fa_sample.wav")
    parser.add_argument("--exaggeration", type=float, default=0.5)
    parser.add_argument("--cfg-weight", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if not args.t3.is_file():
        raise SystemExit(f"Missing T3 weights: {args.t3}")

    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    device = args.device
    print(f"Loading multilingual Chatterbox on {device}...")
    model = ChatterboxMultilingualTTS.from_pretrained(device=device)

    print(f"Loading Persian T3 from {args.t3}...")
    t3_state = load_safetensors(str(args.t3), device="cpu")
    missing, unexpected = model.t3.load_state_dict(t3_state, strict=False)
    print(f"load_state_dict missing={len(missing)} unexpected={len(unexpected)}")
    model.t3.to(device).eval()

    kwargs = {
        "language_id": None,
        "exaggeration": args.exaggeration,
        "cfg_weight": args.cfg_weight,
    }
    if args.voice is not None:
        kwargs["audio_prompt_path"] = str(args.voice)

    print("Generating...")
    with torch.inference_mode():
        wav = model.generate(args.text, **kwargs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ta.save(str(args.out), wav, model.sr)
    print(f"Saved {args.out} (sr={model.sr})")


if __name__ == "__main__":
    main()
