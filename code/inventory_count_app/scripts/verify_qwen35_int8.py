from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify local Qwen3.5-4B int8 loading")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/qwen/Qwen3.5-4B")
    parser.add_argument("--gpu-memory", default="7GiB")
    parser.add_argument("--cpu-memory", default="24GiB")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cache_root = Path(os.environ.get("INVENTORY_REPO_ROOT", str(ROOT))) / ".cache"
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_root / "huggingface" / "transformers"))

    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    print(f"model_dir: {args.model_dir}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    quantization = BitsAndBytesConfig(load_in_8bit=True)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir,
        local_files_only=True,
        trust_remote_code=True,
        quantization_config=quantization,
        device_map="auto",
        max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
    )
    print(f"processor: {type(processor).__name__}")
    print(f"model: {type(model).__name__}")
    if torch.cuda.is_available():
        print(f"gpu_allocated_mb: {torch.cuda.memory_allocated(0) / 1024 / 1024:.2f}")
        print(f"gpu_reserved_mb: {torch.cuda.memory_reserved(0) / 1024 / 1024:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
