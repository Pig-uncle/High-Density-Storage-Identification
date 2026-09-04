from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .catalog import InventoryCatalog


def _read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    data.tofile(str(path))


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _pad_box(bbox: tuple[int, int, int, int], shape: tuple[int, int], ratio: float) -> tuple[int, int, int, int]:
    h, w = shape
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad = int(round(max(bw, bh) * ratio))
    return max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)


def _binarize_crop(crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )
    return cv2.bitwise_and(otsu, adaptive)


def _write_strip_variants(image: np.ndarray, output_path: Path, count: int) -> None:
    if count <= 0:
        return
    h, w = image.shape[:2]
    band_h = max(96, int(round(h * 0.22)))
    if band_h >= h:
        return
    starts = np.linspace(0, h - band_h, count).round().astype(int).tolist()
    for idx, y1 in enumerate(starts):
        y2 = min(h, y1 + band_h)
        crop = image[y1:y2, 0:w].copy()
        binary = _binarize_crop(crop)
        binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        variant = output_path.with_name(f"{output_path.stem}__strip{idx:02d}{output_path.suffix}")
        _write_image(variant, binary_bgr)


def preprocess_reference_image(
    image_path: Path,
    output_path: Path,
    *,
    label: str,
    segmenter: object | None,
    detector: object | None = None,
    padding_ratio: float = 0.18,
    strip_variants: int = 0,
) -> bool:
    image = _read_image(image_path)
    if image is None:
        return False
    h, w = image.shape[:2]
    full_box = (0, 0, w, h)
    base_box = full_box
    if detector is not None:
        try:
            detections = detector.predict(image, names=[label])
        except Exception:
            detections = []
        if detections:
            def rank(det: object) -> float:
                x1, y1, x2, y2 = det.bbox
                area = max(1, x2 - x1) * max(1, y2 - y1)
                return float(det.confidence) * area

            base_box = max(detections, key=rank).bbox
    mask = None
    if segmenter is not None:
        mask = segmenter.segment_box(image, base_box, label)
    bbox = _bbox_from_mask(mask) if mask is not None else None
    if bbox is None:
        bbox = base_box
    x1, y1, x2, y2 = _pad_box(bbox, (h, w), padding_ratio)
    crop = image[y1:y2, x1:x2].copy()
    if mask is not None:
        crop_mask = mask[y1:y2, x1:x2] > 0
        crop[~crop_mask] = 255
    binary = _binarize_crop(crop)
    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    _write_image(output_path, binary_bgr)
    _write_strip_variants(image, output_path, strip_variants)
    return True


def with_preprocessed_references(
    catalog: InventoryCatalog,
    output_dir: Path,
    *,
    segmenter: object | None,
    detector: object | None = None,
    padding_ratio: float = 0.18,
    strip_variants: int = 0,
    max_items: int = 0,
) -> InventoryCatalog:
    items = []
    processed = 0
    for item in catalog.items:
        example_image = item.example_image
        if example_image and (max_items <= 0 or processed < max_items):
            source = Path(example_image)
            target = output_dir / source.name
            if target.exists():
                example_image = str(target)
                processed += 1
            else:
                ok = preprocess_reference_image(
                    source,
                    target,
                    label=item.name,
                    segmenter=segmenter,
                    detector=detector,
                    padding_ratio=padding_ratio,
                    strip_variants=strip_variants,
                )
                if ok:
                    example_image = str(target)
                    processed += 1
        items.append(replace(item, example_image=example_image))
    return InventoryCatalog(items)
