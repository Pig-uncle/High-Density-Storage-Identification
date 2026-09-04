from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .env import configure_runtime_env, repo_root
from .sam3_adapter import ADAPTER_CONTRACT


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    label: str
    confidence: float
    mask: np.ndarray | None = None


class YOLOEDetector:
    def __init__(self, weights: str, names: list[str], device: str, conf_threshold: float) -> None:
        configure_runtime_env()
        weights_path = Path(weights)
        if weights.endswith(".pt") and not weights_path.exists():
            raise FileNotFoundError(
                f"YOLOE weights are not available locally: {weights}. "
                "Download/copy the weights first and pass the local path with --yoloe-weights."
            )
        try:
            from ultralytics import YOLOE  # type: ignore
        except Exception as exc:
            raise RuntimeError("ultralytics with YOLOE support is required.") from exc
        self.names = names
        self.conf_threshold = conf_threshold
        self.model = YOLOE(weights, verbose=False)
        self.device = _resolve_device(device)
        self.active_names: list[str] = []
        self.vocab_cache: dict[tuple[str, ...], Any] = {}

    def set_names(self, names: list[str]) -> None:
        if names == self.active_names:
            return
        key = tuple(names)
        embeddings = self.vocab_cache.get(key)
        if embeddings is None:
            cwd = Path.cwd()
            mobileclip_dir = repo_root() / "models" / "yoloe"
            if (mobileclip_dir / "mobileclip_blt.ts").exists():
                os.chdir(mobileclip_dir)
            try:
                embeddings = self.model.get_text_pe(names)
            finally:
                os.chdir(cwd)
            self.vocab_cache[key] = embeddings
        self.model.set_classes(names, embeddings)
        self.active_names = names

    def predict(self, image: np.ndarray, names: list[str] | None = None) -> list[Detection]:
        names = names or self.names
        self.set_names(names)
        results = self.model.predict(image, conf=self.conf_threshold, device=self.device, verbose=False)
        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            masks = getattr(result, "masks", None)
            if boxes is None:
                continue
            mask_data = None
            if masks is not None and getattr(masks, "data", None) is not None:
                mask_data = masks.data.cpu().numpy()
            for idx, box in enumerate(boxes):
                xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
                cls_id = int(box.cls[0].item()) if box.cls is not None else -1
                label = names[cls_id] if 0 <= cls_id < len(names) else ""
                conf = float(box.conf[0].item()) if box.conf is not None else 0.0
                mask = None
                if mask_data is not None and idx < len(mask_data):
                    mask = (mask_data[idx] > 0.5).astype("uint8")
                    if mask.shape[:2] != image.shape[:2]:
                        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                detections.append(Detection(bbox=tuple(xyxy), label=label, confidence=conf, mask=mask))
        return detections


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class SigLIPMatcher:
    def __init__(self, model_path: str | None, device: str = "auto", cache_path: Path | None = None) -> None:
        configure_runtime_env()
        self.available = False
        self.model_path = model_path or "google/siglip-base-patch16-224"
        self.device = _resolve_device(device)
        self.cache_path = cache_path
        self.image_embeddings: dict[str, list[np.ndarray]] = {}
        self.text_embeddings: dict[str, np.ndarray] = {}
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
            self.torch = torch
            self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
            self.model = AutoModel.from_pretrained(self.model_path, local_files_only=True).to(self.device)
            self.model.eval()
            self.available = True
        except Exception as exc:
            self.load_error = repr(exc)
            self.available = False

    def _pil(self, image: np.ndarray):
        from PIL import Image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image
        return Image.fromarray(rgb)

    def _read_image(self, image_path: str) -> np.ndarray | None:
        data = np.fromfile(image_path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def _normalize(self, array: np.ndarray) -> np.ndarray:
        while array.ndim > 1:
            array = array.mean(axis=0)
        norm = np.linalg.norm(array)
        return array / max(float(norm), 1e-12)

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        if not self.available:
            return np.zeros((1,), dtype=np.float32)
        with self.torch.inference_mode():
            inputs = self.processor(images=self._pil(image), return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            if hasattr(self.model, "get_image_features"):
                emb = self.model.get_image_features(**inputs)
            else:
                emb = self.model(**inputs).image_embeds
            return self._normalize(emb[0].detach().float().cpu().numpy())

    def encode_text(self, text: str) -> np.ndarray:
        if not self.available:
            return np.zeros((1,), dtype=np.float32)
        if text in self.text_embeddings:
            return self.text_embeddings[text]
        with self.torch.inference_mode():
            inputs = self.processor(text=[text], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            if hasattr(self.model, "get_text_features"):
                emb = self.model.get_text_features(**inputs)
            else:
                emb = self.model(**inputs).text_embeds
            value = self._normalize(emb[0].detach().float().cpu().numpy())
            self.text_embeddings[text] = value
            return value

    def build_catalog_cache(self, item_records: list[tuple[str, str | None, str]]) -> None:
        if not self.available:
            return
        if self.cache_path and self.cache_path.exists():
            try:
                data = np.load(self.cache_path, allow_pickle=True)
                keys = data["keys"].tolist()
                values = data["values"]
                if values.ndim == 2:
                    grouped: dict[str, list[np.ndarray]] = {}
                    for idx, key in enumerate(keys):
                        grouped.setdefault(str(key), []).append(values[idx])
                    self.image_embeddings = grouped
                else:
                    self.image_embeddings = {}
            except Exception:
                self.image_embeddings = {}
        changed = False
        for item_id, image_path, text in item_records:
            if image_path and item_id not in self.image_embeddings and Path(image_path).exists():
                embeddings = []
                for path in self._reference_paths(Path(image_path)):
                    img = self._read_image(str(path))
                    if img is not None:
                        embeddings.append(self.encode_image(img))
                if embeddings:
                    self.image_embeddings[item_id] = embeddings
                    changed = True
            self.encode_text(text)
        if changed and self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            keys_list = []
            values_list = []
            for key, embeddings in self.image_embeddings.items():
                for embedding in embeddings:
                    keys_list.append(key)
                    values_list.append(embedding)
            keys = np.array(keys_list, dtype=object)
            values = np.stack(values_list) if len(values_list) else np.empty((0, 1))
            np.savez_compressed(self.cache_path, keys=keys, values=values)

    def _reference_paths(self, image_path: Path) -> list[Path]:
        paths = [image_path]
        if image_path.parent.name.endswith("_cv"):
            original_dir = image_path.parent.with_name(image_path.parent.name[:-3])
            original = original_dir / image_path.name
            if original.exists():
                paths.append(original)
        paths.extend(sorted(image_path.parent.glob(f"{image_path.stem}__*.jpeg")))
        paths.extend(sorted(image_path.parent.glob(f"{image_path.stem}__*.jpg")))
        paths.extend(sorted(image_path.parent.glob(f"{image_path.stem}__*.png")))
        seen = set()
        unique = []
        for path in paths:
            key = str(path)
            if key not in seen and path.exists():
                unique.append(path)
                seen.add(key)
        return unique

    def score_item(self, crop: np.ndarray, item_id: str, text: str) -> float:
        if not self.available:
            return 0.0
        crop_emb = self.encode_image(crop)
        return self._score_embedding(crop_emb, item_id, text)

    def _score_embedding(self, crop_emb: np.ndarray, item_id: str, text: str) -> float:
        scores: list[float] = []
        if item_id in self.image_embeddings:
            scores.extend(float(np.dot(crop_emb, embedding)) for embedding in self.image_embeddings[item_id])
        text_emb = self.encode_text(text)
        scores.append(float(np.dot(crop_emb, text_emb)))
        return max(0.0, min(1.0, (max(scores) + 1.0) / 2.0))

    def score_items(self, crop: np.ndarray, item_records: list[tuple[str, str]]) -> list[float]:
        if not self.available:
            return [0.0 for _ in item_records]
        crop_emb = self.encode_image(crop)
        return [self._score_embedding(crop_emb, item_id, text) for item_id, text in item_records]


class SAM3Segmenter:
    def __init__(self, module_path: str | None, require_sam3: bool) -> None:
        self.available = False
        self.adapter: Any = None
        if not module_path:
            if require_sam3:
                raise RuntimeError("SAM3 adapter is required but --sam3-module was not provided.")
            return
        module = importlib.import_module(module_path)
        if not hasattr(module, "SAM3Adapter"):
            raise RuntimeError(f"{module_path} must expose {ADAPTER_CONTRACT}")
        self.adapter = module.SAM3Adapter()
        self.available = True

    def refine(self, image: np.ndarray, detection: Detection) -> Detection:
        if not self.available:
            return detection
        mask = self.adapter.segment_box(image, detection.bbox, detection.label)
        detection.mask = mask.astype("uint8") if mask is not None else detection.mask
        return detection
