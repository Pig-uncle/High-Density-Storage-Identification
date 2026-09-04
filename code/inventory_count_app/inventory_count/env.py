from __future__ import annotations

import os
import tempfile
from pathlib import Path


def repo_root() -> Path:
    override = os.environ.get("INVENTORY_REPO_ROOT")
    if override:
        return Path(override).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / ".venv_inventory").exists() or (parent / "models").exists():
            return parent
    return Path(__file__).resolve().parents[1]


def configure_runtime_env(root: Path | None = None) -> Path:
    root = root or repo_root()
    cache = root / ".cache"
    native_cache = Path(tempfile.gettempdir()) / "inventory_count_native_cache"
    mapping = {
        "PADDLE_PDX_CACHE_HOME": native_cache / "paddlex",
        "USERPROFILE": native_cache / "userprofile",
        "HOME": native_cache / "userprofile",
        "YOLO_CONFIG_DIR": cache / "ultralytics",
        "MPLCONFIGDIR": cache / "matplotlib",
        "LOCALAPPDATA": cache / "localappdata",
        "HF_HOME": native_cache / "huggingface",
        "TRANSFORMERS_CACHE": native_cache / "huggingface" / "transformers",
        "HF_HUB_CACHE": native_cache / "huggingface" / "hub",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key, value in mapping.items():
        os.environ[key] = str(value)
    for key, value in mapping.items():
        if key == "PYTHONDONTWRITEBYTECODE":
            continue
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    return cache
