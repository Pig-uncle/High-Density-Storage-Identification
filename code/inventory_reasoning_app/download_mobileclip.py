"""Download the exact official checkpoint tested by this application."""
from pathlib import Path
from huggingface_hub import hf_hub_download
from mobileclip_classifier import MODEL_REVISION

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[2] / "models/mobileclip2/MobileCLIP2-S4"
    for name in ("mobileclip2_s4.pt", "LICENSE", "README.md", "config.json"):
        print(hf_hub_download("apple/MobileCLIP2-S4", name, revision=MODEL_REVISION, local_dir=target))
