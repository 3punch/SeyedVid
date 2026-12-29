#!/usr/bin/env python3
"""Text-to-music/sound helper for SeyedVid (MusicGen, runs in the audio venv).

The main worker starts this script with the venv Python under `.seyedvid/audio/venv`,
so torch/transformers stay out of the system Python.

Commands:
  prepare   download the model into the Hugging Face cache (HF_HOME)
  generate  write one mono WAV clip for a prompt
"""

from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

DEFAULT_MODEL = "facebook/musicgen-small"

# Skip the duplicate checkpoints: pytorch_model.bin == model.safetensors and
# state_dict.bin is the old split format.
ALLOW_PATTERNS = [
    "*.json",
    "*.txt",
    "*.model",
    "tokenizer.json",
    "model.safetensors",
    "compression_state_dict.bin",
]


def prepare(model: str) -> Path:
    from huggingface_hub import snapshot_download

    started = time.time()
    path = snapshot_download(model, allow_patterns=ALLOW_PATTERNS)
    print(f"audio model ready in {time.time() - started:.1f}s: {path}", flush=True)
    return Path(path)


def generate(model: str, prompt: str, seconds: float, output: Path, seed: int) -> None:
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    started = time.time()
    processor = AutoProcessor.from_pretrained(model)
    net = MusicgenForConditionalGeneration.from_pretrained(model)
    net.eval()
    frame_rate = int(net.config.audio_encoder.frame_rate)
    sample_rate = int(net.config.audio_encoder.sampling_rate)
    torch.manual_seed(seed)
    inputs = processor(text=[prompt], padding=True, return_tensors="pt")
    max_new_tokens = max(frame_rate, int(round(seconds * frame_rate)) + 2)
    with torch.no_grad():
        audio_values = net.generate(
            **inputs, do_sample=True, guidance_scale=3.0, max_new_tokens=max_new_tokens
        )
    audio = audio_values[0, 0].detach().float().cpu()
    peak = audio.abs().max().clamp(min=1e-6)
    pcm = (audio / peak * 0.9 * 32767).clamp(-32768, 32767).to(torch.int16).numpy().tobytes()
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    print(
        f"audio generated in {time.time() - started:.1f}s: {output} "
        f"({output.stat().st_size / 1e6:.2f} MB, {sample_rate} Hz, "
        f"{audio.numel() / sample_rate:.2f} s)",
        flush=True,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="download the audio model")
    prep.add_argument("--model", default=DEFAULT_MODEL)

    gen = sub.add_parser("generate", help="write one WAV clip for a prompt")
    gen.add_argument("--model", default=DEFAULT_MODEL)
    gen.add_argument("--prompt", required=True)
    # Keep standalone audio output long-only; callers can explicitly request a
    # shorter benchmark clip by passing --seconds.
    gen.add_argument("--seconds", type=float, default=600.0)
    gen.add_argument("--output", required=True)
    gen.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.model)
    else:
        generate(args.model, args.prompt, args.seconds, Path(args.output), args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
