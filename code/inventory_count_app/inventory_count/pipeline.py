from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook

from .catalog import InventoryCatalog, InventoryItem
from .models import Detection, SAM3Segmenter, SigLIPMatcher, YOLOEDetector
from .ocr import MissingOCRBackend, OCRToken, build_ocr_backend, recognize_best_effort
from .specs import choose_spec, score_spec_from_ocr


@dataclass
class PipelineConfig:
    catalog: InventoryCatalog
    image_dir: Path | None
    image_file: Path | None
    output_dir: Path
    yoloe_weights: str
    siglip_model: str | None
    siglip_cache_path: Path
    sam3_module: str | None
    detector_mode: str
    sam3_prompts: str
    sam3_threshold: float
    sam3_mask_threshold: float
    sam3_min_area_ratio: float
    sam3_max_area_ratio: float
    device: str
    tile_size: int
    tile_overlap: float
    resize_long_side: int
    conf_threshold: float
    spec_threshold: float
    ambiguous_margin: float
    max_images: int
    prompt_batch_size: int
    class_agnostic_iou: float
    containment_threshold: float
    visual_candidate_scope: str
    ocr_policy: str
    ocr_max_variants: int
    allow_missing_models: bool
    require_sam3: bool
    require_ocr: bool


def _image_paths(image_dir: Path | None, image_file: Path | None, max_images: int) -> list[Path]:
    supported = {".jpg", ".jpeg", ".png"}
    if image_file is not None:
        if image_file.suffix.lower() not in supported:
            raise ValueError(f"Unsupported image file extension: {image_file}")
        if not image_file.exists():
            raise FileNotFoundError(f"Image file not found: {image_file}")
        return [image_file]
    if image_dir is None:
        raise ValueError("Either image_dir or image_file must be provided")
    paths = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in supported])
    return paths[:max_images] if max_images > 0 else paths


def _read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise RuntimeError(f"Could not encode image: {path}")
    data.tofile(str(path))


def _resize_long_side(image: np.ndarray, long_side: int) -> tuple[np.ndarray, float, float]:
    if long_side <= 0:
        return image, 1.0, 1.0
    h, w = image.shape[:2]
    current = max(h, w)
    if current <= long_side:
        return image, 1.0, 1.0
    scale = long_side / current
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, w / new_w, h / new_h


def _tiles(image: np.ndarray, tile_size: int, overlap: float) -> list[tuple[np.ndarray, int, int]]:
    h, w = image.shape[:2]
    if max(h, w) <= tile_size:
        return [(image, 0, 0)]
    stride = max(1, int(tile_size * (1.0 - overlap)))
    xs = list(range(0, max(w - tile_size, 0) + 1, stride))
    ys = list(range(0, max(h - tile_size, 0) + 1, stride))
    if not xs or xs[-1] != max(w - tile_size, 0):
        xs.append(max(w - tile_size, 0))
    if not ys or ys[-1] != max(h - tile_size, 0):
        ys.append(max(h - tile_size, 0))
    out = []
    for y in ys:
        for x in xs:
            out.append((image[y : y + tile_size, x : x + tile_size], x, y))
    return out


def _chunks(values: list[str], size: int) -> list[list[str]]:
    size = max(1, size)
    return [values[idx : idx + size] for idx in range(0, len(values), size)]


def _offset_detection(det: Detection, xoff: int, yoff: int, full_shape: tuple[int, int]) -> Detection:
    x1, y1, x2, y2 = det.bbox
    mask = None
    if det.mask is not None:
        mask = np.zeros(full_shape, dtype="uint8")
        mh, mw = det.mask.shape[:2]
        mask[yoff : yoff + mh, xoff : xoff + mw] = det.mask[: full_shape[0] - yoff, : full_shape[1] - xoff]
    return Detection((x1 + xoff, y1 + yoff, x2 + xoff, y2 + yoff), det.label, det.confidence, mask)


def _scale_detection(det: Detection, sx: float, sy: float, full_shape: tuple[int, int]) -> Detection:
    if sx == 1.0 and sy == 1.0:
        return det
    x1, y1, x2, y2 = det.bbox
    bbox = (
        int(round(x1 * sx)),
        int(round(y1 * sy)),
        int(round(x2 * sx)),
        int(round(y2 * sy)),
    )
    mask = det.mask
    if mask is not None and mask.shape[:2] != full_shape:
        mask = cv2.resize(mask.astype("uint8"), (full_shape[1], full_shape[0]), interpolation=cv2.INTER_NEAREST)
    return Detection(bbox, det.label, det.confidence, mask)


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom else 0.0


def _intersection_over_min_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    min_area = min(area_a, area_b)
    return inter / min_area if min_area else 0.0


def _is_duplicate_box(
    bbox: tuple[int, int, int, int],
    old_bbox: tuple[int, int, int, int],
    *,
    iou_threshold: float,
    containment_threshold: float,
) -> bool:
    return _iou(bbox, old_bbox) >= iou_threshold or _intersection_over_min_area(bbox, old_bbox) >= containment_threshold


def _dedupe(
    detections: list[Detection],
    threshold: float = 0.55,
    class_agnostic_threshold: float = 0.0,
    containment_threshold: float = 0.0,
) -> list[Detection]:
    ordered = sorted(detections, key=lambda det: det.confidence, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        duplicate = any(
            (det.label == old.label and _iou(det.bbox, old.bbox) >= threshold)
            or (class_agnostic_threshold > 0 and _iou(det.bbox, old.bbox) >= class_agnostic_threshold)
            or (containment_threshold > 0 and _intersection_over_min_area(det.bbox, old.bbox) >= containment_threshold)
            for old in kept
        )
        if not duplicate:
            kept.append(det)
    return kept


def _filter_by_area(
    detections: list[Detection],
    image_shape: tuple[int, int],
    min_area_ratio: float,
    max_area_ratio: float,
) -> list[Detection]:
    h, w = image_shape
    image_area = max(1, h * w)
    kept = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        area_ratio = max(0, x2 - x1) * max(0, y2 - y1) / image_area
        if min_area_ratio <= area_ratio <= max_area_ratio:
            kept.append(det)
    return kept


def _dedupe_refined(
    detections: list[tuple[Detection, tuple[int, int, int, int]]],
    *,
    iou_threshold: float,
    containment_threshold: float,
) -> list[tuple[Detection, tuple[int, int, int, int]]]:
    ordered = sorted(detections, key=lambda item: item[0].confidence, reverse=True)
    kept: list[tuple[Detection, tuple[int, int, int, int]]] = []
    for detection, bbox in ordered:
        if any(
            _is_duplicate_box(
                bbox,
                old_bbox,
                iou_threshold=iou_threshold,
                containment_threshold=containment_threshold,
            )
            for _old_detection, old_bbox in kept
        ):
            continue
        kept.append((detection, bbox))
    return kept


def _crop(image: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 8) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    return image[y1:y2, x1:x2]


def _bbox_from_mask(mask: np.ndarray | None) -> tuple[int, int, int, int] | None:
    if mask is None:
        return None
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _expand_prompt_box_for_sam(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    h, w = image_shape
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    aspect = max(bw / bh, bh / bw)
    if aspect < 4.0:
        pad = int(round(max(bw, bh) * 0.12))
        return max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    long_side = max(bw, bh)
    if bh >= bw:
        xpad = int(round(long_side * 0.08))
        ypad = int(round(long_side * 0.18))
    else:
        xpad = int(round(long_side * 0.18))
        ypad = int(round(long_side * 0.08))
    return max(0, x1 - xpad), max(0, y1 - ypad), min(w, x2 + xpad), min(h, y2 + ypad)


def _score_item(
    item: InventoryItem,
    ocr_text: str,
    visual_score: float,
    det_score: float,
) -> tuple[InventoryItem, str, float, list[str]]:
    ocr_score, matched = score_spec_from_ocr(item.spec, ocr_text)
    if ocr_text.strip():
        combined = 0.50 * ocr_score + 0.30 * visual_score + 0.20 * det_score
    else:
        combined = 0.75 * visual_score + 0.25 * det_score
    return item, item.spec, combined, matched


def _choose_spec(scored: list[tuple[InventoryItem, str, float, list[str]]], threshold: float, ambiguous_margin: float) -> tuple[InventoryItem | None, object]:
    spec_choice = choose_spec([(spec, score, matched) for _, spec, score, matched in scored], threshold, ambiguous_margin)
    best_item = None
    for item, spec, score, _ in sorted(scored, key=lambda value: value[2], reverse=True):
        if spec == spec_choice.spec and abs(score - spec_choice.score) < 1e-9:
            best_item = item
            break
    if best_item is None and scored:
        best_item = sorted(scored, key=lambda value: value[2], reverse=True)[0][0]
    return best_item, spec_choice


def _should_run_ocr(policy: str, scored_without_ocr: list[tuple[InventoryItem, str, float, list[str]]], candidates: list[InventoryItem]) -> bool:
    if policy == "always":
        return True
    if policy == "never":
        return False
    if len(candidates) <= 1:
        return False
    ordered = sorted(scored_without_ocr, key=lambda item: item[2], reverse=True)
    if not ordered:
        return False
    if ordered[0][2] < 0.45:
        return True
    return len(ordered) > 1 and ordered[0][2] - ordered[1][2] < 0.08


def _gpu_stats() -> dict:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_available": False}
        return {
            "cuda_available": True,
            "device": torch.cuda.get_device_name(0),
            "allocated_mb": round(torch.cuda.memory_allocated(0) / 1024 / 1024, 2),
            "reserved_mb": round(torch.cuda.memory_reserved(0) / 1024 / 1024, 2),
            "max_allocated_mb": round(torch.cuda.max_memory_allocated(0) / 1024 / 1024, 2),
        }
    except Exception as exc:
        return {"cuda_available": False, "error": repr(exc)}


def _clear_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _annotate(image: np.ndarray, rows: list[dict]) -> np.ndarray:
    canvas = image.copy()
    for row in rows:
        mask = row.get("_mask")
        if mask is not None:
            mask_bool = mask.astype(bool)
            overlay = canvas.copy()
            overlay[mask_bool] = (0, 180, 255)
            canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
        x1, y1, x2, y2 = row["bbox"]
        color = (0, 180, 255) if row["status"] == "auto_spec" else (0, 0, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
    return _draw_labels(canvas, rows)


def _draw_labels(image: np.ndarray, rows: list[dict]) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw, ImageFont

        font_candidates = [
            Path("C:/Windows/Fonts/msyh.ttc"),
            Path("C:/Windows/Fonts/simhei.ttf"),
            Path("C:/Windows/Fonts/simsun.ttc"),
        ]
        font_path = next((path for path in font_candidates if path.exists()), None)
        font = ImageFont.truetype(str(font_path), 28) if font_path else ImageFont.load_default()
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for row in rows:
            x1, y1, _x2, _y2 = row["bbox"]
            label = f"{row['name']} | {row['spec_status']} | {row['confidence']:.2f}"
            y = max(4, y1 - 36)
            bbox = draw.textbbox((x1, y), label, font=font)
            draw.rectangle((bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2), fill=(0, 0, 0))
            draw.text((x1, y), label, font=font, fill=(255, 255, 255))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        for row in rows:
            x1, y1, _x2, _y2 = row["bbox"]
            label = f"{row['name']} | {row['spec_status']} | {row['confidence']:.2f}"
            cv2.putText(image, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return image


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            public = {key: value for key, value in row.items() if not key.startswith("_")}
            fh.write(json.dumps(public, ensure_ascii=False) + "\n")


def _write_workbook(path: Path, detail_rows: list[dict], catalog: InventoryCatalog) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "照片明细"
    headers = ["image", "name", "detected_name", "spec", "spec_status", "count", "confidence", "ocr_text", "matched_tokens", "bbox", "mask_path"]
    ws.append(headers)
    for row in detail_rows:
        ws.append([
            row["image"],
            row["name"],
            row.get("detected_name", ""),
            row["spec"],
            row["spec_status"],
            1,
            row["confidence"],
            row["ocr_text"],
            ",".join(row["matched_tokens"]),
            json.dumps(row["bbox"], ensure_ascii=False),
            row.get("mask_path", ""),
        ])

    summary = wb.create_sheet("物资汇总")
    summary.append(["name", "spec", "count", "avg_confidence"])
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in detail_rows:
        grouped.setdefault((row["name"], row["spec"]), []).append(float(row["confidence"]))
    for (name, spec), scores in sorted(grouped.items()):
        summary.append([name, spec, len(scores), sum(scores) / len(scores)])

    review = wb.create_sheet("规格待复核")
    review.append(headers)
    for row in detail_rows:
        if row["spec_status"] != "auto_spec":
            review.append([
                row["image"],
                row["name"],
                row.get("detected_name", ""),
                row["spec"],
                row["spec_status"],
                1,
                row["confidence"],
                row["ocr_text"],
                ",".join(row["matched_tokens"]),
                json.dumps(row["bbox"], ensure_ascii=False),
                row.get("mask_path", ""),
            ])

    ocr = wb.create_sheet("OCR原文记录")
    ocr.append(["image", "name", "bbox", "ocr_text", "ocr_tokens"])
    for row in detail_rows:
        ocr.append([row["image"], row["name"], json.dumps(row["bbox"]), row["ocr_text"], json.dumps(row["ocr_tokens"], ensure_ascii=False)])

    catalog_ws = wb.create_sheet("物资目录")
    catalog_ws.append(["item_id", "row", "type", "name", "spec", "spec_tokens", "example_image"])
    for item in catalog.items:
        catalog_ws.append([item.item_id, item.row, item.item_type, item.name, item.spec, ",".join(item.spec_tokens), item.example_image or ""])

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def run_pipeline(config: PipelineConfig) -> None:
    annotations_dir = config.output_dir / "annotations"
    masks_dir = config.output_dir / "masks"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    matcher = SigLIPMatcher(config.siglip_model, device=config.device, cache_path=config.siglip_cache_path)
    matcher.build_catalog_cache([(item.item_id, item.example_image, f"{item.name} {item.spec}") for item in config.catalog.items])
    detector = None
    segmenter = None
    concept_segmenter = None
    if config.detector_mode == "sam3-only":
        from sam3_concept_adapter import SAM3ConceptAdapter

        concept_segmenter = SAM3ConceptAdapter(device=None if config.device == "auto" else config.device)
    else:
        weights_path = Path(config.yoloe_weights)
        skip_missing_weights = config.allow_missing_models and config.yoloe_weights.endswith(".pt") and not weights_path.exists()
        try:
            if skip_missing_weights:
                raise RuntimeError(f"YOLOE weights not found locally: {config.yoloe_weights}")
            detector = YOLOEDetector(config.yoloe_weights, config.catalog.names, config.device, config.conf_threshold)
        except Exception:
            if not config.allow_missing_models:
                raise
            detector = None

        if detector is None:
            _write_workbook(config.output_dir / "inventory_count.xlsx", [], config.catalog)
            _write_jsonl(config.output_dir / "detections.jsonl", [])
            manifest = {
                "status": "catalog_only_missing_models",
                "reason": "YOLOE could not be initialized; no detections were generated.",
                "catalog_items": len(config.catalog.items),
                "unique_names": len(config.catalog.names),
                "siglip_available": matcher.available,
                "siglip_error": getattr(matcher, "load_error", ""),
                "gpu": _gpu_stats(),
            }
            (config.output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            return

        try:
            segmenter = SAM3Segmenter(config.sam3_module, config.require_sam3)
        except Exception as exc:
            manifest = {
                "status": "blocked_missing_sam3",
                "reason": str(exc),
                "catalog_items": len(config.catalog.items),
                "unique_names": len(config.catalog.names),
                "siglip_available": matcher.available,
                "siglip_error": getattr(matcher, "load_error", ""),
                "gpu": _gpu_stats(),
            }
            (config.output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            raise
    ocr_backend = MissingOCRBackend() if config.ocr_policy == "never" else build_ocr_backend(config.require_ocr, use_gpu=False)

    image_paths = _image_paths(config.image_dir, config.image_file, config.max_images)
    all_rows: list[dict] = []
    raw_sam3_candidates = 0
    filtered_sam3_candidates = 0
    start = time.time()
    for image_path in image_paths:
        image = _read_image(image_path)
        if image is None:
            continue
        refined_detections: list[tuple[Detection, tuple[int, int, int, int]]] = []
        if config.detector_mode == "sam3-only":
            prompts = [prompt.strip() for prompt in config.sam3_prompts.split(",") if prompt.strip()]
            detections = []
            for prompt in prompts:
                assert concept_segmenter is not None
                candidates = concept_segmenter.segment_text(
                    image,
                    prompt,
                    threshold=config.sam3_threshold,
                    mask_threshold=config.sam3_mask_threshold,
                )
                raw_sam3_candidates += len(candidates)
                detections.extend(
                    Detection(tuple(int(v) for v in cand["bbox"]), cand["prompt"], float(cand["score"]), cand["mask"].astype("uint8"))
                    for cand in candidates
                )
            detections = _filter_by_area(
                detections,
                image.shape[:2],
                config.sam3_min_area_ratio,
                config.sam3_max_area_ratio,
            )
            filtered_sam3_candidates += len(detections)
            detections = _dedupe(
                detections,
                class_agnostic_threshold=max(config.class_agnostic_iou, 0.80),
                containment_threshold=max(config.containment_threshold, 0.82),
            )
            refined_detections = [(detection, _bbox_from_mask(detection.mask) or detection.bbox) for detection in detections]
        else:
            infer_image, sx, sy = _resize_long_side(image, config.resize_long_side)
            detections: list[Detection] = []
            tile_size = config.tile_size
            while True:
                try:
                    for tile, xoff, yoff in _tiles(infer_image, tile_size, config.tile_overlap):
                        for names in _chunks(config.catalog.names, config.prompt_batch_size):
                            assert detector is not None
                            tile_dets = detector.predict(tile, names=names)
                            detections.extend(_offset_detection(det, xoff, yoff, infer_image.shape[:2]) for det in tile_dets)
                    break
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower() or tile_size <= 1024:
                        raise
                    detections.clear()
                    tile_size = 1024
                    _clear_cuda()
            detections = _dedupe(
                detections,
                class_agnostic_threshold=config.class_agnostic_iou,
                containment_threshold=config.containment_threshold,
            )
            detections = [_scale_detection(det, sx, sy, image.shape[:2]) for det in detections]
            for detection in detections:
                sam_bbox = _expand_prompt_box_for_sam(detection.bbox, image.shape[:2])
                sam_detection = Detection(sam_bbox, detection.label, detection.confidence, detection.mask)
                assert segmenter is not None
                sam_detection = segmenter.refine(image, sam_detection)
                detection.mask = sam_detection.mask
                refined_bbox = _bbox_from_mask(detection.mask) or sam_bbox
                refined_detections.append((detection, refined_bbox))
            refined_detections = _dedupe_refined(
                refined_detections,
                iou_threshold=max(config.class_agnostic_iou, 0.55),
                containment_threshold=config.containment_threshold,
            )

        image_rows: list[dict] = []
        for idx, (detection, refined_bbox) in enumerate(refined_detections):
            crop = _crop(image, refined_bbox)
            if config.visual_candidate_scope == "global":
                name_candidates = config.catalog.items
            else:
                name_candidates = config.catalog.by_name.get(detection.label, [])
                if not name_candidates and config.catalog.items:
                    name_candidates = config.catalog.items
            item_records = [(item.item_id, f"{item.name} {item.spec}") for item in name_candidates]
            visual_values = matcher.score_items(crop, item_records)
            visual_scores = list(zip(name_candidates, visual_values))
            scored_no_ocr = [_score_item(item, "", visual_score, detection.confidence) for item, visual_score in visual_scores]
            if _should_run_ocr(config.ocr_policy, scored_no_ocr, name_candidates):
                ocr_tokens: list[OCRToken] = recognize_best_effort(ocr_backend, crop, max_variants=config.ocr_max_variants)
            else:
                ocr_tokens = []
            ocr_text = " ".join(token.text for token in ocr_tokens)
            scored = [_score_item(item, ocr_text, visual_score, detection.confidence) for item, visual_score in visual_scores]
            best_item, spec_choice = _choose_spec(scored, config.spec_threshold, config.ambiguous_margin)
            final_name = best_item.name if best_item is not None else detection.label
            top_candidates = [
                {
                    "name": item.name,
                    "spec": spec,
                    "score": round(float(score), 4),
                    "matched_tokens": matched,
                }
                for item, spec, score, matched in sorted(scored, key=lambda value: value[2], reverse=True)[:5]
            ]
            row = {
                "image": image_path.name,
                "instance_id": f"{image_path.stem}_{idx:04d}",
                "name": final_name,
                "detected_name": detection.label,
                "spec": spec_choice.spec,
                "spec_status": spec_choice.status,
                "status": spec_choice.status,
                "confidence": round(float(detection.confidence), 4),
                "spec_score": round(spec_choice.score, 4),
                "matched_tokens": spec_choice.matched_tokens,
                "top_candidates": top_candidates,
                "ocr_text": ocr_text,
                "ocr_tokens": [asdict(token) for token in ocr_tokens],
                "bbox": [int(v) for v in refined_bbox],
                "sam3_used": config.detector_mode == "sam3-only" or bool(segmenter and segmenter.available),
                "detector_mode": config.detector_mode,
                "ocr_backend": ocr_backend.name,
                "siglip_available": matcher.available,
                "mask_path": "",
            }
            if detection.mask is not None:
                mask_name = f"{row['instance_id']}.png"
                _write_image(masks_dir / mask_name, detection.mask.astype("uint8") * 255)
                row["mask_path"] = str(masks_dir / mask_name)
                row["_mask"] = detection.mask
            image_rows.append(row)
            all_rows.append({key: value for key, value in row.items() if not key.startswith("_")})
        annotated = _annotate(image, image_rows)
        _write_image(annotations_dir / image_path.name, annotated)

    _write_jsonl(config.output_dir / "detections.jsonl", all_rows)
    _write_workbook(config.output_dir / "inventory_count.xlsx", all_rows, config.catalog)
    manifest = {
        "status": "complete",
        "detector_mode": config.detector_mode,
        "images": len(image_paths),
        "detections": len(all_rows),
        "seconds": round(time.time() - start, 2),
        "ocr_backend": ocr_backend.name,
        "sam3_used": config.detector_mode == "sam3-only" or bool(segmenter and segmenter.available),
        "sam3_prompts": [prompt.strip() for prompt in config.sam3_prompts.split(",") if prompt.strip()] if config.detector_mode == "sam3-only" else [],
        "raw_sam3_candidates": raw_sam3_candidates,
        "filtered_sam3_candidates": filtered_sam3_candidates,
        "siglip_available": matcher.available,
        "siglip_error": getattr(matcher, "load_error", ""),
        "class_agnostic_iou": config.class_agnostic_iou,
        "containment_threshold": config.containment_threshold,
        "gpu": _gpu_stats(),
    }
    (config.output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
