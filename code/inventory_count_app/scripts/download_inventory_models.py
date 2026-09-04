from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inventory_count.env import configure_runtime_env, repo_root


YOLOE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg.pt"
MOBILECLIP_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip_blt.ts"


def download_yoloe(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 100_000_000:
        print(f"YOLOE weights already exist: {output}")
        return
    import requests

    with requests.get(YOLOE_URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        tmp = output.with_suffix(output.suffix + ".tmp")
        with tmp.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
        tmp.replace(output)
    print(f"YOLOE weights written: {output}")


def download_file(url: str, output: Path, min_bytes: int = 100_000) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size >= min_bytes:
        print(f"Already exists: {output}")
        return
    import requests

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        tmp = output.with_suffix(output.suffix + ".tmp")
        with tmp.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
        tmp.replace(output)
    print(f"Downloaded: {output}")


def cache_siglip(model_name: str) -> None:
    from transformers import AutoModel, AutoProcessor

    AutoProcessor.from_pretrained(model_name)
    AutoModel.from_pretrained(model_name)
    print(f"SigLIP cached: {model_name}")


def cache_paddleocr() -> None:
    import torch  # noqa: F401
    from paddleocr import PaddleOCR

    try:
        PaddleOCR(lang="ch", use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=True, use_gpu=False, show_log=False)
    except TypeError:
        PaddleOCR(use_angle_cls=True, lang="ch")
    print("PaddleOCR initialized and model cache checked")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download/cache inventory counting models")
    parser.add_argument("--models-dir", type=Path, default=repo_root() / "models")
    parser.add_argument("--siglip-model", default="google/siglip-base-patch16-224")
    parser.add_argument("--skip-yoloe", action="store_true")
    parser.add_argument("--skip-siglip", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    return parser.parse_args()


def main() -> int:
    configure_runtime_env()
    args = parse_args()
    if not args.skip_yoloe:
        download_yoloe(args.models_dir / "yoloe" / "yoloe-11s-seg.pt")
        download_file(MOBILECLIP_URL, args.models_dir / "yoloe" / "mobileclip_blt.ts")
    if not args.skip_siglip:
        cache_siglip(args.siglip_model)
    if not args.skip_ocr:
        cache_paddleocr()
    print("SAM3 is not auto-downloaded. Provide an official/user SAM3 adapter via --sam3-module.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
