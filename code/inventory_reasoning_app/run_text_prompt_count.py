from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from openpyxl import Workbook, load_workbook
from PIL import Image


APP_ROOT = Path(__file__).resolve().parents[1] / "inventory_count_app"
sys.path.insert(0, str(APP_ROOT))

from inventory_count.env import configure_runtime_env, repo_root
from inventory_count.specs import normalize_spec_tokens
from sam3_concept_adapter import SAM3ConceptAdapter
from catalog_photos import embedded_cell_images
from depth_roi import (
    DepthRoiResult,
    compute_depth_roi,
    filter_sam_candidate_by_depth,
    find_paired_depth_path,
    infer_location_and_layer,
    read_depth_image,
)


SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class TextCatalogItem:
    item_id: str
    row: int
    item_type: str
    name: str
    spec: str
    spec_tokens: list[str]
    description: str = ""
    location: str = ""
    inventory_quantity: str = ""
    photo_cells: list[str] = field(default_factory=list)


@dataclass
class TextCatalog:
    items: list[TextCatalogItem]
    by_name: dict[str, list[TextCatalogItem]]
    names_by_type: dict[str, list[str]]
    source_path: str = ""
    sheet_name: str = ""
    image_map: dict[str, str] = field(default_factory=dict)
    source_signature: tuple[int, int] | None = None

    @property
    def names(self) -> list[str]:
        return sorted(self.by_name)


@dataclass
class Candidate:
    image_path: Path
    instance_id: str
    prompt: str
    sam3_score: float
    bbox: tuple[int, int, int, int]
    mask: np.ndarray
    area_ratio: float
    crop_path: Path | None = None
    mask_path: Path | None = None
    qwen_decision: dict[str, Any] | None = None
    raw_crop_path: Path | None = None
    asset_error: str = ""


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description="SAM3 crop + text-only Qwen two-stage inventory classification")
    parser.add_argument("--catalog-xlsx", default=root / "data" / "密集库1-8库.xlsx", type=Path)
    parser.add_argument("--image", required=True, type=Path, help="Single warehouse photo or directory")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sheet-name", default="Sheet2")
    parser.add_argument("--sam3-model-dir", type=Path, default=root / "models" / "sam3" / "facebook_sam3")
    parser.add_argument("--sam3-prompts", default="tool,industrial tool,hardware,hammer,wrench,shackle,sling,connector,gauge,screw,cleaner")
    parser.add_argument("--sam3-threshold", default=0.25, type=float)
    parser.add_argument("--sam3-mask-threshold", default=0.5, type=float)
    parser.add_argument("--sam3-long-side", default=1600, type=int, help="Resize image long side for SAM3 candidate generation; 0 keeps original")
    parser.add_argument("--min-area-ratio", default=0.005, type=float)
    parser.add_argument("--max-area-ratio", default=0.85, type=float)
    parser.add_argument("--dedupe-iou", default=0.80, type=float)
    parser.add_argument("--dedupe-containment", default=0.82, type=float)
    parser.add_argument("--qwen-model-dir", type=Path, default=root / "models" / "qwen" / "Qwen3.5-4B")
    parser.add_argument("--qwen-backend", default="transformers", choices=["siliconflow", "vllm", "transformers", "auto"], help="Qwen inference backend. transformers is the default local int8 backend; siliconflow is an optional remote vision API backend.")
    parser.add_argument("--no-qwen-thinking", action="store_true", help="Disable Qwen thinking mode. Thinking is enabled by default.")
    parser.add_argument("--classifier-type", choices=["qwen", "mobileclip2"], default="qwen")
    parser.add_argument("--mobileclip-model-dir", type=Path, default=root / "models/mobileclip2/MobileCLIP2-S4")
    parser.add_argument("--mobileclip-cache-dir", type=Path, default=root / ".cache/mobileclip2")
    parser.add_argument("--mobileclip-alpha", type=float, default=0.5)
    parser.add_argument("--qwen-name-max-new-tokens", default=220, type=int)
    parser.add_argument("--qwen-spec-max-new-tokens", default=260, type=int)
    parser.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-images", default=0, type=int)
    parser.add_argument("--max-candidates", default=0, type=int)
    parser.add_argument("--name-confidence-threshold", default=0.45, type=float)
    parser.add_argument("--spec-confidence-threshold", default=0.65, type=float)
    parser.add_argument("--depth-image", type=Path, default=None, help="Optional explicit 16UC1 depth PNG path; auto-discovered when omitted")
    parser.add_argument("--location", default="", help="Optional location hint (e.g. 2.1.2 for layer 1, 1.2.1 for layer 2)")
    parser.add_argument("--no-depth-roi", action="store_true", help="Disable depth-based foreground ROI segmentation")
    return parser.parse_args()


def clean_cell(value: Any) -> str:
    return "" if value is None else str(value).strip()


def safe_id(value: str) -> str:
    value = re.sub(r"[\\/:*?\"<>|\s]+", "_", value.strip())
    value = re.sub(r"_+", "_", value)
    return value.strip("_") or "item"


def build_text_catalog(workbook_path: Path, sheet_name: str) -> TextCatalog:
    wb = load_workbook(workbook_path, read_only=True, data_only=True)
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"Sheet {sheet_name!r} not found. Available sheets: {wb.sheetnames}")
    ws = wb[sheet_name]
    headers = [clean_cell(ws.cell(1, col).value) for col in range(1, ws.max_column + 1)]
    header_aliases = {
        "type": ["物资类型（设备/工具/物料）"],
        "name": ["物资名称"],
        "spec": ["物资的规格型号"],
    }
    fallback_cols = {"type": 4, "name": 5, "spec": 6}

    def find_col(kind: str) -> int:
        for alias in header_aliases[kind]:
            if alias in headers:
                return headers.index(alias) + 1
        fallback = fallback_cols[kind]
        if fallback <= ws.max_column:
            return fallback
        raise ValueError(f"Workbook is missing required header for {kind}; headers={headers}")

    type_col = find_col("type")
    name_col = find_col("name")
    spec_col = find_col("spec")
    description_col = 0
    description_keywords = ["qwen视觉判别描述", "视觉判别描述", "图像特征", "物资描述", "description"]
    for idx, header in enumerate(normalized_headers, start=1):
        if any(normalized_header(keyword) in header for keyword in description_keywords):
            description_col = idx
            break
    seen: dict[str, int] = {}
    items: list[TextCatalogItem] = []
    for row in range(2, ws.max_row + 1):
        item_type = clean_cell(ws.cell(row, type_col).value)
        name = clean_cell(ws.cell(row, name_col).value)
        spec = clean_cell(ws.cell(row, spec_col).value)
        if not name and not spec:
            continue
        base_id = safe_id(f"{name}_{spec}")[:80]
        seen[base_id] = seen.get(base_id, 0) + 1
        items.append(
            TextCatalogItem(
                item_id=f"{base_id}_{seen[base_id]:03d}",
                row=row,
                item_type=item_type,
                name=name,
                spec=spec,
                spec_tokens=normalize_spec_tokens(spec),
            )
        )
    by_name: dict[str, list[TextCatalogItem]] = {}
    names_by_type: dict[str, set[str]] = {}
    for item in items:
        by_name.setdefault(item.name, []).append(item)
        names_by_type.setdefault(item.item_type or "未分类", set()).add(item.name)
    return TextCatalog(items, by_name, {key: sorted(value) for key, value in names_by_type.items()})


def build_text_catalog(workbook_path: Path, sheet_name: str) -> TextCatalog:
    headers: list[str]
    rows: list[tuple[int, list[Any]]]
    if workbook_path.suffix.lower() == ".xls":
        try:
            import pandas as pd
        except Exception as exc:
            raise RuntimeError("Reading .xls catalogs requires pandas and xlrd. Install xlrd in the active venv.") from exc
        try:
            df = pd.read_excel(workbook_path, sheet_name=sheet_name)
        except ValueError:
            df = pd.read_excel(workbook_path, sheet_name=0)
        headers = [clean_cell(col) for col in df.columns]
        rows = [(idx + 2, list(values)) for idx, values in enumerate(df.itertuples(index=False, name=None))]
    else:
        wb = load_workbook(workbook_path, read_only=True, data_only=True)
        if sheet_name not in wb.sheetnames:
            raise ValueError(f"Sheet {sheet_name!r} not found. Available sheets: {wb.sheetnames}")
        ws = wb[sheet_name]
        if ws.max_column is None or ws.max_row is None:
            ws.calculate_dimension(force=True)
        # Read-only worksheets are streamed; repeated ws.cell() re-scans XML.
        # Iterating once is important for the larger, image-heavy inventory file.
        sheet_rows = ws.iter_rows(values_only=True)
        headers = [clean_cell(value) for value in next(sheet_rows, ())]
        rows = [(row, list(values)) for row, values in enumerate(sheet_rows, start=2)]

    def normalized_header(value: str) -> str:
        return re.sub(r"[\s_（）()/\\-]+", "", value.strip().lower())

    normalized_headers = [normalized_header(h) for h in headers]
    header_keywords = {
        "type": ["物资类型", "类别", "分类", "type", "category"],
        "name": ["物资名称", "名称", "品名", "name", "itemname", "materialname"],
        "spec": ["规格型号", "规格", "型号", "spec", "model", "specification"],
    }
    fallback_cols = {"name": 5, "spec": 6}

    def find_col(kind: str) -> int:
        for idx, header in enumerate(normalized_headers, start=1):
            if any(normalized_header(keyword) in header for keyword in header_keywords[kind]):
                return idx
        if kind == "type":
            return 0
        fallback = fallback_cols[kind]
        if fallback <= len(headers):
            return fallback
        raise ValueError(f"Workbook is missing required header for {kind}; headers={headers}")

    type_col = find_col("type")
    name_col = find_col("name")
    spec_col = find_col("spec")

    def row_cell(values: list[Any], one_based_col: int) -> Any:
        if one_based_col <= 0:
            return ""
        idx = one_based_col - 1
        return values[idx] if 0 <= idx < len(values) else ""

    description_col = 0
    description_keywords = ["qwen视觉判别描述", "视觉判别描述", "图像特征", "物资描述", "description"]
    for idx, header in enumerate(normalized_headers, start=1):
        if any(normalized_header(keyword) in header for keyword in description_keywords):
            description_col = idx
            break

    seen: dict[str, int] = {}
    items: list[TextCatalogItem] = []
    def optional_col(aliases: list[str]) -> int:
        return next((i for i, header in enumerate(normalized_headers, 1)
                     if header in [normalized_header(alias) for alias in aliases]), 0)

    location_col = optional_col(["库位", "货位", "location"])
    quantity_col = optional_col(["数量", "库存数量", "quantity"])
    photo_col = optional_col(["照片", "图片", "photo"])
    image_map = embedded_cell_images(workbook_path, sheet_name) if photo_col else {}
    from openpyxl.utils import get_column_letter
    image_col_prefix = get_column_letter(photo_col) if photo_col else ""
    location_photos: dict[str, list[str]] = {}
    for row, values in rows:
        cell = f"{image_col_prefix}{row}"
        location = clean_cell(row_cell(values, location_col))
        if location and cell in image_map:
            location_photos.setdefault(location, []).append(cell)
    for row, values in rows:
        item_type = clean_cell(row_cell(values, type_col))
        name = clean_cell(row_cell(values, name_col))
        spec = clean_cell(row_cell(values, spec_col))
        description = clean_cell(row_cell(values, description_col))
        if not item_type:
            item_type = name
        if not name and not spec:
            continue
        base_id = safe_id(f"{name}_{spec}")[:80]
        seen[base_id] = seen.get(base_id, 0) + 1
        items.append(
            TextCatalogItem(
                item_id=f"{base_id}_{seen[base_id]:03d}",
                row=row,
                item_type=item_type,
                name=name,
                spec=spec,
                spec_tokens=normalize_spec_tokens(spec),
                description=description,
                location=clean_cell(row_cell(values, location_col)),
                inventory_quantity=clean_cell(row_cell(values, quantity_col)),
                photo_cells=location_photos.get(clean_cell(row_cell(values, location_col)), []).copy(),
            )
        )
    by_name: dict[str, list[TextCatalogItem]] = {}
    names_by_type: dict[str, set[str]] = {}
    for item in items:
        by_name.setdefault(item.name, []).append(item)
        names_by_type.setdefault(item.item_type or "未分类", set()).add(item.name)
    if workbook_path.suffix.lower() != ".xls":
        wb.close()
    stat = workbook_path.stat()
    return TextCatalog(items, by_name, {key: sorted(value) for key, value in names_by_type.items()},
                       str(workbook_path.resolve()), sheet_name, image_map, (stat.st_size, stat.st_mtime_ns))


def portable_output_path(path: Path | None) -> str:
    if not path:
        return ""
    try:
        return path.resolve().relative_to(repo_root().resolve()).as_posix()
    except ValueError:
        return str(path)


def attach_catalog_candidates(rows: list[dict[str, Any]], catalog: TextCatalog, force_review: bool = True) -> None:
    """Expose same-name source rows as candidates, never as confirmed stock."""
    inventory_catalog = any(item.location or item.inventory_quantity for item in catalog.items)
    for row in rows:
        row["catalog_candidates"] = [
            {"row": item.row, "name": item.name, "spec": item.spec,
             "location": item.location, "inventory_quantity": item.inventory_quantity,
             "photo_cells": item.photo_cells}
            for item in catalog.by_name.get(row.get("name", ""), [])
        ]
        if force_review and inventory_catalog and row.get("status") != "invalid_candidate":
            row["needs_review"] = True
            row["classification_confirmed"] = False
            row["status"] = "name_review_required"
            warning = "清单外物品可能被误归类；名称和规格需人工确认"
            row["name_reason"] = (row.get("name_reason", "") + "；" + warning).strip("；")


def save_text_catalog(catalog: TextCatalog, path: Path) -> None:
    payload = {
        "items": [item.__dict__ for item in catalog.items],
        "unique_names": catalog.names,
        "names_by_type": catalog.names_by_type,
        "counts": {"items": len(catalog.items), "unique_names": len(catalog.names)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise RuntimeError(f"Could not encode image: {path}")
    data.tofile(str(path))


def image_paths(path: Path, max_images: int) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_IMAGES:
            raise ValueError(f"Unsupported image extension: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Image input not found: {path}")
    paths = sorted(
        p for p in path.iterdir()
        if p.suffix.lower() in SUPPORTED_IMAGES and not p.stem.lower().endswith("_depth")
    )
    return paths[:max_images] if max_images > 0 else paths


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom else 0.0


def bbox_containment(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    min_area = min(area_a, area_b)
    return inter / min_area if min_area else 0.0


def crop_image(image: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 12) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    return image[y1:y2, x1:x2]


def resize_long_side(image: np.ndarray, long_side: int) -> tuple[np.ndarray, float, float]:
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


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def filter_and_dedupe(
    candidates: list[Candidate],
    min_area_ratio: float,
    max_area_ratio: float,
    iou_threshold: float,
    containment_threshold: float,
    max_candidates: int,
) -> list[Candidate]:
    filtered = [c for c in candidates if min_area_ratio <= c.area_ratio <= max_area_ratio]
    kept: list[Candidate] = []
    for cand in sorted(filtered, key=lambda c: c.sam3_score, reverse=True):
        duplicate = any(
            bbox_iou(cand.bbox, old.bbox) >= iou_threshold
            or bbox_containment(cand.bbox, old.bbox) >= containment_threshold
            for old in kept
        )
        if not duplicate:
            kept.append(cand)
        if max_candidates > 0 and len(kept) >= max_candidates:
            break
    return kept


def collect_sam3_candidates(args: argparse.Namespace, paths: list[Path]) -> tuple[list[Candidate], dict[str, Any]]:
    log = getattr(args, "log_callback", None) or (lambda _message: None)
    sam = getattr(args, "sam3_adapter", None)
    owns_sam = sam is None
    if sam is None:
        log(f"SAM loading model: {args.sam3_model_dir}")
        sam = SAM3ConceptAdapter(model_dir=str(args.sam3_model_dir), device=None if args.device == "auto" else args.device)
    else:
        log("Using preloaded SAM3 adapter from WebUI cache.")
    prompts = [p.strip() for p in args.sam3_prompts.split(",") if p.strip()]
    log(f"SAM model ready. prompts={len(prompts)}")
    all_candidates: list[Candidate] = []
    raw_count = 0
    depth_filtered_count = 0
    use_depth_roi = bool(getattr(args, "use_depth_roi", not getattr(args, "no_depth_roi", False)))
    explicit_depth = getattr(args, "depth_image", None)
    explicit_location = str(getattr(args, "location", "") or "").strip()
    precomputed_rois: dict[str, DepthRoiResult] = getattr(args, "precomputed_depth_rois", None) or {}
    depth_roi_map: dict[str, DepthRoiResult] = {}
    last_roi: DepthRoiResult | None = None
    for image_index, image_path in enumerate(paths, start=1):
        log(f"SAM reading image {image_index}/{len(paths)}: {image_path}")
        image = read_image(image_path)
        h, w = image.shape[:2]
        image_area = max(1, h * w)
        roi_result: DepthRoiResult | None = None
        if use_depth_roi:
            resolved_key = str(image_path.resolve())
            if resolved_key in precomputed_rois:
                roi_result = precomputed_rois[resolved_key]
                depth_roi_map[resolved_key] = roi_result
                last_roi = roi_result
                log(
                    f"Depth ROI active (precomputed): location={roi_result.location or 'auto'}, "
                    f"layer={roi_result.layer or 'auto'}, front_mm={roi_result.front_mm:.0f}, "
                    f"max_fg_mm={roi_result.max_fg_mm:.0f}, fg_ratio={roi_result.fg_pixel_ratio:.3f}"
                )
            else:
                depth_path = find_paired_depth_path(image_path, explicit_depth if len(paths) == 1 else None)
                if depth_path is not None:
                    try:
                        loc_norm, layer_num = infer_location_and_layer(image_path, explicit_location=explicit_location or None)
                        dep = read_depth_image(depth_path)
                        roi_result = compute_depth_roi(image, dep, location=loc_norm, layer=layer_num, depth_path=depth_path)
                        depth_roi_map[resolved_key] = roi_result
                        last_roi = roi_result
                        log(
                            f"Depth ROI active: location={roi_result.location or 'auto'}, "
                            f"layer={roi_result.layer or 'auto'}, depth={depth_path.name}, "
                            f"front_mm={roi_result.front_mm:.0f}, max_fg_mm={roi_result.max_fg_mm:.0f}, "
                            f"fg_ratio={roi_result.fg_pixel_ratio:.3f}, bay_window={roi_result.bay_window}"
                        )
                    except Exception as exc:
                        log(f"Depth ROI computation failed, falling back to full image: {exc!r}")
                        roi_result = None
        source_for_sam = roi_result.masked_rgb if roi_result is not None else image
        infer_image, sx, sy = resize_long_side(source_for_sam, args.sam3_long_side)
        ih, iw = infer_image.shape[:2]
        log(f"SAM image prepared: original={w}x{h}, infer={iw}x{ih}, scale=({sx:.3f},{sy:.3f}), depth_roi={roi_result is not None}")
        per_image: list[Candidate] = []
        for prompt_index, prompt in enumerate(prompts, start=1):
            start = time.time()
            log(f"SAM segmenting prompt {prompt_index}/{len(prompts)}: {prompt}")
            rows = sam.segment_text(infer_image, prompt, threshold=args.sam3_threshold, mask_threshold=args.sam3_mask_threshold)
            log(f"SAM prompt done: {prompt}, rows={len(rows)}, seconds={time.time() - start:.2f}")
            raw_count += len(rows)
            for idx, row in enumerate(rows):
                rx1, ry1, rx2, ry2 = tuple(int(v) for v in row["bbox"])
                bbox = (
                    max(0, min(w, int(round(rx1 * sx)))),
                    max(0, min(h, int(round(ry1 * sy)))),
                    max(0, min(w, int(round(rx2 * sx)))),
                    max(0, min(h, int(round(ry2 * sy)))),
                )
                mask = row["mask"].astype("uint8")
                if mask.shape[:2] != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                if roi_result is not None:
                    kept, clipped_mask, clipped_bbox, _metrics = filter_sam_candidate_by_depth(mask, roi_result)
                    if not kept:
                        depth_filtered_count += 1
                        continue
                    mask = clipped_mask
                    bbox = clipped_bbox
                x1, y1, x2, y2 = bbox
                area_ratio = max(0, x2 - x1) * max(0, y2 - y1) / image_area
                per_image.append(
                    Candidate(
                        image_path=image_path,
                        instance_id=f"{image_path.stem}_{prompt}_{idx:04d}",
                        prompt=prompt,
                        sam3_score=float(row["score"]),
                        bbox=bbox,
                        mask=mask,
                        area_ratio=float(area_ratio),
                    )
                )
        log(f"SAM filtering/deduping image candidates: before={len(per_image)} (depth_filtered={depth_filtered_count})")
        deduped = filter_and_dedupe(
            per_image,
            args.min_area_ratio,
            args.max_area_ratio,
            args.dedupe_iou,
            args.dedupe_containment,
            args.max_candidates,
        )
        log(f"SAM filtering/deduping done: after={len(deduped)}")
        all_candidates.extend(deduped)
    setattr(args, "depth_roi_map", depth_roi_map)
    if owns_sam:
        log("SAM releasing model and CUDA cache.")
        del sam
        clear_cuda()
    else:
        log("SAM kept loaded in WebUI cache.")
    log(f"SAM collection complete: raw={raw_count}, depth_filtered={depth_filtered_count}, kept={len(all_candidates)}")
    stats: dict[str, Any] = {
        "raw_sam3_candidates": raw_count,
        "depth_filtered_candidates": depth_filtered_count,
        "sam3_candidates": len(all_candidates),
    }
    if last_roi is not None:
        stats["depth_roi"] = last_roi.to_summary()
    return all_candidates, stats


def write_candidate_assets(candidates: list[Candidate], output_dir: Path) -> None:
    image_cache: dict[Path, np.ndarray] = {}
    run_id = int(time.time() * 1000)
    for idx, cand in enumerate(candidates):
        image = image_cache.get(cand.image_path)
        if image is None:
            image = read_image(cand.image_path)
            image_cache[cand.image_path] = image
        try:
            crop, raw_crop = white_background_crop(image, cand.mask, cand.bbox)
        except ValueError as exc:
            cand.crop_path = None
            cand.asset_error = str(exc)
            continue
        crop_name = f"{cand.image_path.stem}_{run_id}_{idx:04d}.png"
        mask_name = f"{cand.image_path.stem}_{run_id}_{idx:04d}.png"
        cand.crop_path = output_dir / "crops" / crop_name
        cand.mask_path = output_dir / "masks" / mask_name
        cand.raw_crop_path = output_dir / "raw_crops" / crop_name
        write_image(cand.raw_crop_path, raw_crop)
        write_image(cand.crop_path, crop)
        write_image(cand.mask_path, cand.mask * 255)


def white_background_crop(image: np.ndarray, mask: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    if mask.ndim != 2 or mask.shape != image.shape[:2]:
        raise ValueError("mask_shape_mismatch")
    if not np.any(mask):
        raise ValueError("empty_instance_mask")
    raw = crop_image(image, bbox).copy()
    local_mask = crop_image(mask, bbox) > 0
    if not raw.size or not np.any(local_mask):
        raise ValueError("empty_crop_or_mask")
    white = raw.copy()
    white[~local_mask] = 255
    return white, raw


class QwenTransformersEngine:
    backend_name = "transformers"
    max_image_long_side = 768

    def __init__(self, model_dir: Path, device: str, enable_thinking: bool = True) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.enable_thinking = enable_thinking
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
        if device == "cpu":
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=torch.float32,
            )
        else:
            quantization = BitsAndBytesConfig(load_in_8bit=True)
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=True,
                quantization_config=quantization,
                device_map="auto",
                max_memory={0: "5500MiB", "cpu": "24GiB"},
            )
        self.model.eval()

    def generate(self, crop_path: Path, prompt: str, max_new_tokens: int) -> str:
        image = Image.open(crop_path).convert("RGB")
        if max(image.size) > self.max_image_long_side:
            scale = self.max_image_long_side / max(image.size)
            resized = (
                max(1, int(round(image.width * scale))),
                max(1, int(round(image.height * scale))),
            )
            image = image.resize(resized, Image.Resampling.LANCZOS)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            try:
                inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                )
        except Exception:
            inputs = self.processor(text=[prompt], images=[image], return_tensors="pt")
        inputs = {key: value.to(self.model.device) if hasattr(value, "to") else value for key, value in inputs.items()}
        input_tokens = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else 0
        image_patches = int(inputs["pixel_values"].shape[0]) if "pixel_values" in inputs else 0
        print(
            f"Qwen input prepared: image={image.width}x{image.height}, "
            f"input_tokens={input_tokens}, image_patches={image_patches}",
            flush=True,
        )
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        input_len = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
        generated = output_ids[:, input_len:] if input_len else output_ids
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]


class QwenSiliconFlowEngine:
    backend_name = "siliconflow"
    max_image_long_side = 1536

    def __init__(self, enable_thinking: bool = True, log_callback: Any | None = None) -> None:
        self.enable_thinking = enable_thinking
        self.log = log_callback or (lambda _message: None)
        self.api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
        self.base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
        self.model = os.environ.get("SILICONFLOW_MODEL", "Qwen/Qwen3.6-35B-A3B").strip()
        if not self.api_key:
            raise RuntimeError(
                "SiliconFlow API key is missing. Set SILICONFLOW_API_KEY or enter it in the WebUI API key field."
            )
        if not self.model:
            raise RuntimeError("SiliconFlow model is empty.")

    def _image_data_url(self, crop_path: Path) -> tuple[str, tuple[int, int]]:
        image = Image.open(crop_path).convert("RGB")
        if max(image.size) > self.max_image_long_side:
            scale = self.max_image_long_side / max(image.size)
            image = image.resize(
                (
                    max(1, int(round(image.width * scale))),
                    max(1, int(round(image.height * scale))),
                ),
                Image.Resampling.LANCZOS,
            )
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}", image.size

    @staticmethod
    def _safe_http_error(exc: urllib.error.HTTPError) -> str:
        try:
            payload = json.loads(exc.read().decode("utf-8", errors="replace"))
            detail = payload.get("message") or payload.get("error") or payload.get("detail")
            if isinstance(detail, dict):
                detail = detail.get("message") or detail.get("type")
            return str(detail or exc.reason)[:500]
        except Exception:
            return str(exc.reason)[:500]

    def generate(self, crop_path: Path, prompt: str, max_new_tokens: int) -> str:
        image_url, image_size = self._image_data_url(crop_path)
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "stream": True,
            "temperature": 0,
            "max_tokens": int(max_new_tokens),
            "enable_thinking": bool(self.enable_thinking),
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
            method="POST",
        )
        self.log(
            f"SiliconFlow request started: model={self.model}, image={image_size[0]}x{image_size[1]}, "
            f"max_tokens={max_new_tokens}, thinking={self.enable_thinking}"
        )
        parts: list[str] = []
        reasoning_chars = 0
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        reasoning = delta.get("reasoning_content")
                        if content:
                            parts.append(str(content))
                        if reasoning:
                            reasoning_chars += len(str(reasoning))
                    except (TypeError, ValueError, KeyError):
                        continue
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"SiliconFlow API HTTP {exc.code}: {self._safe_http_error(exc)}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"SiliconFlow API connection failed: {exc.reason}") from exc
        result = "".join(parts).strip()
        self.log(
            f"SiliconFlow request complete: model={self.model}, response_chars={len(result)}, "
            f"reasoning_chars={reasoning_chars}"
        )
        if not result:
            raise RuntimeError("SiliconFlow API returned no answer content.")
        return result


class QwenVllmEngine:
    backend_name = "vllm"

    def __init__(self, model_dir: Path, device: str, enable_thinking: bool = True) -> None:
        if device == "cpu":
            raise RuntimeError("vLLM backend requires CUDA for this workflow; use --qwen-backend transformers on CPU.")
        try:
            from transformers import AutoProcessor
            from vllm import LLM, SamplingParams
        except Exception as exc:
            raise RuntimeError(
                "vLLM is not installed or cannot be imported in this environment. "
                "Install vllm in the inventory venv, or use --qwen-backend transformers."
            ) from exc

        self.SamplingParams = SamplingParams
        self.enable_thinking = enable_thinking
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
        self.llm = LLM(
            model=str(model_dir),
            trust_remote_code=True,
            dtype="auto",
            gpu_memory_utilization=0.88,
            max_num_seqs=1,
            limit_mm_per_prompt={"image": 1},
        )

    def generate(self, crop_path: Path, prompt: str, max_new_tokens: int) -> str:
        image = Image.open(crop_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            text_prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            text_prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        sampling = self.SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        outputs = self.llm.generate(
            [{"prompt": text_prompt, "multi_modal_data": {"image": image}}],
            sampling_params=sampling,
            use_tqdm=False,
        )
        if not outputs or not outputs[0].outputs:
            return ""
        return outputs[0].outputs[0].text


class QwenTextClassifier:
    def __init__(
        self,
        model_dir: Path,
        device: str,
        name_tokens: int,
        spec_tokens: int,
        backend: str = "vllm",
        log_callback: Any | None = None,
        enable_thinking: bool = True,
    ) -> None:
        self.name_tokens = name_tokens
        self.spec_tokens = spec_tokens
        self.backend = backend
        self.log = log_callback or (lambda _message: None)
        self.enable_thinking = enable_thinking
        self.engine = self._load_engine(model_dir, device, backend)

    def _load_engine(self, model_dir: Path, device: str, backend: str) -> Any:
        if backend == "siliconflow":
            self.log(
                "Loading Qwen with SiliconFlow API backend: "
                f"model={os.environ.get('SILICONFLOW_MODEL', 'Qwen/Qwen3.6-35B-A3B')}, "
                f"thinking={self.enable_thinking}"
            )
            return QwenSiliconFlowEngine(self.enable_thinking, self.log)
        if backend == "transformers":
            self.log(f"Loading Qwen with Transformers int8 backend: {model_dir}, thinking={self.enable_thinking}")
            return QwenTransformersEngine(model_dir, device, self.enable_thinking)
        if backend == "vllm":
            self.log(f"Loading Qwen with vLLM backend: {model_dir}, thinking={self.enable_thinking}")
            return QwenVllmEngine(model_dir, device, self.enable_thinking)
        self.log(f"Loading Qwen with auto backend: trying vLLM first: {model_dir}")
        try:
            engine = QwenVllmEngine(model_dir, device, self.enable_thinking)
            self.log("Qwen vLLM backend loaded successfully.")
            return engine
        except Exception as exc:
            self.log(f"Qwen vLLM backend failed, falling back to Transformers: {exc!r}")
            return QwenTransformersEngine(model_dir, device, self.enable_thinking)

    @property
    def backend_name(self) -> str:
        return getattr(self.engine, "backend_name", self.backend)

    def log_raw_text(self, label: str, crop_path: Path, text: str, limit: int = 600) -> None:
        one_line = re.sub(r"\s+", " ", str(text or "")).strip()
        if len(one_line) > limit:
            one_line = one_line[:limit] + "...<truncated>"
        self.log(f"{label}: crop={crop_path.name}, text={one_line or '<empty>'}")

    def classify(self, crop_path: Path, catalog: TextCatalog, args: argparse.Namespace) -> dict[str, Any]:
        shortlist_prompt = build_name_prompt(catalog)
        self.log(f"Qwen shortlist stage started: crop={crop_path.name}, catalog_names={len(catalog.names)}")
        raw_shortlist = self.generate(crop_path, shortlist_prompt, self.name_tokens)
        self.log(f"Qwen shortlist stage returned: crop={crop_path.name}, chars={len(raw_shortlist)}")
        self.log_raw_text("Qwen shortlist_raw_text", crop_path, raw_shortlist)
        parsed_shortlist = parse_json_object(raw_shortlist)
        shortlist, shortlist_valid, shortlist_error = constrain_shortlist(parsed_shortlist, catalog, raw_shortlist, limit=5)
        self.log(
            f"Qwen shortlist constrained: crop={crop_path.name}, valid={shortlist_valid}, "
            f"candidates={shortlist}, error={shortlist_error or '-'}"
        )
        if not shortlist_valid or not shortlist:
            return {
                "is_valid_instance": False,
                "name": "",
                "name_confidence": 0.0,
                "needs_review": True,
                "reason": shortlist_error or "no_valid_shortlist",
                "visible_evidence": "",
                "name_parse_error": shortlist_error,
                "spec": "",
                "spec_confidence": 0.0,
                "status": "invalid_candidate",
                "name_raw_text": raw_shortlist,
                "spec_raw_text": "",
                "qwen_backend": self.backend_name,
            }

        detailed_prompt = build_progressive_detail_prompt(shortlist, catalog)
        detail_items = [item for name in shortlist for item in catalog.by_name.get(name, [])]
        self.log(
            f"Qwen detail stage started: crop={crop_path.name}, shortlist={len(shortlist)}, "
            f"loaded_variants={len(detail_items)}"
        )
        raw_detail = self.generate(crop_path, detailed_prompt, self.spec_tokens)
        self.log(f"Qwen detail stage returned: crop={crop_path.name}, chars={len(raw_detail)}")
        self.log_raw_text("Qwen detail_raw_text", crop_path, raw_detail)
        parsed_detail = parse_json_object(raw_detail)
        shortlist_catalog = TextCatalog(
            items=detail_items,
            by_name={name: catalog.by_name[name] for name in shortlist if name in catalog.by_name},
            names_by_type={},
        )
        name_result = constrain_name(parsed_detail, shortlist_catalog, raw_detail)
        specs = catalog.by_name.get(name_result["name"], [])
        spec_result = constrain_spec(parsed_detail, specs, raw_detail)
        self.log(
            f"Qwen detail constrained: crop={crop_path.name}, name={name_result.get('name') or '-'}, "
            f"spec={spec_result.get('spec') or '-'}, name_conf={name_result.get('name_confidence')}, "
            f"spec_conf={spec_result.get('spec_confidence')}"
        )
        if name_result["name_confidence"] < args.name_confidence_threshold:
            name_result["needs_review"] = True
        status = "auto_spec"
        if name_result["needs_review"]:
            status = "name_review_required"
        if spec_result["needs_review"] or spec_result["spec_confidence"] < args.spec_confidence_threshold:
            status = "spec_review_required"
            spec_result["needs_review"] = True
        return {
            **name_result,
            **spec_result,
            "needs_review": name_result["needs_review"] or spec_result["needs_review"],
            "status": status,
            "shortlist": shortlist,
            "name_raw_text": raw_shortlist,
            "spec_raw_text": raw_detail,
            "qwen_backend": self.backend_name,
        }

    def generate(self, crop_path: Path, prompt: str, max_new_tokens: int) -> str:
        return self.engine.generate(crop_path, prompt, max_new_tokens)


def _build_name_prompt_legacy(catalog: TextCatalog) -> str:
    name_entries = []
    for name in catalog.names:
        items = catalog.by_name.get(name, [])
        item_types = sorted({item.item_type for item in items if item.item_type})
        specs = []
        for item in items[:12]:
            spec_text = item.spec
            if item.spec_tokens:
                spec_text = f"{spec_text} ({', '.join(item.spec_tokens[:8])})"
            specs.append(spec_text)
        name_entries.append({"name": name, "types": item_types[:4], "specs": specs})
    return (
        "你是仓库物资图片分类员。输入图片是 SAM3 从仓库照片中分割出来的一个候选物体 crop。\n"
        "只根据图片和下面 Excel 文字目录分类。不要使用任何参照图片，不要创造目录外名称。\n"
        "先判断这个 crop 是否是一个完整、独立、可分类的物资实例；如果不是，is_valid_instance=false。\n"
        "如果是，请只从目录里的 name 选择一个。必须综合 name、types、specs 判断，不要只按泛称选择。\n"
        "当多个 name 都能描述物体时，优先选择更具体、更接近可见品牌/结构/材质/规格的 name；例如红色锤头、黄黑纤维柄的大锤优先考虑“世达大锤”，不要直接选泛称“大锤”。\n"
        "如果只能判断泛称但无法区分具体名称，可以选择最接近的 name，但 needs_review=true，并在 reason 说明候选接近。\n"
        "无法确定则 name=\"unknown\" 且 needs_review=true。\n"
        "只输出 JSON，不要 Markdown，不要解释。字段：is_valid_instance,name,name_confidence,needs_review,reason,visible_evidence。\n"
        f"Excel 物资名称目录：{json.dumps(name_entries, ensure_ascii=False)}"
    )


def _build_spec_prompt_legacy(name: str, specs: list[TextCatalogItem]) -> str:
    payload = [
        {"spec": item.spec, "spec_tokens": item.spec_tokens, "item_type": item.item_type}
        for item in specs
    ]
    return (
        f"你已经把图片中的物体大类判断为：{name}。\n"
        "现在只在下面该物资名称下的规格型号候选中选择小类。不要创造候选外规格。\n"
        "如果图片上看不清规格文字、尺寸、重量、材质或型号，needs_review=true；不要硬判。\n"
        "只输出 JSON，不要 Markdown，不要解释。字段：spec,spec_confidence,needs_review,reason,visible_evidence。\n"
        f"规格候选：{json.dumps(payload, ensure_ascii=False)}"
    )


def _build_name_prompt_compact_legacy(catalog: TextCatalog) -> str:
    name_entries: list[dict[str, Any]] = []
    for name in catalog.names:
        items = catalog.by_name.get(name, [])
        item_types = sorted({item.item_type for item in items if item.item_type})
        name_entries.append({"name": name, "types": item_types[:2]})
    return (
        "你是仓库物资图片分类员。图片是 SAM3 分割出的单个候选物体。\n"
        "先判断它是否为完整、独立、可分类的物资；否则令 is_valid_instance=false。\n"
        "若有效，只能从下列目录选择一个完全一致的 name，不得创造名称。"
        "无法确定时使用 name=\"unknown\"。\n"
        "只输出 JSON，字段为 is_valid_instance,name,name_confidence,needs_review,reason,visible_evidence。\n"
        f"候选目录：{json.dumps(name_entries, ensure_ascii=False, separators=(',', ':'))}"
    )


def build_spec_prompt(name: str, specs: list[TextCatalogItem]) -> str:
    payload = [
        {"spec": item.spec, "spec_tokens": item.spec_tokens, "item_type": item.item_type}
        for item in specs
    ]
    return (
        f"图片中的物资名称已判定为：{name}。\n"
        "只能从下列候选规格中选择一个完全一致的 spec，不得创造规格。"
        "若图片中看不清文字、尺寸、重量、材质或型号，令 needs_review=true。\n"
        "只输出 JSON，字段为 spec,spec_confidence,needs_review,reason,visible_evidence。\n"
        f"规格候选：{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def build_name_prompt(catalog: TextCatalog) -> str:
    entries: list[dict[str, Any]] = []
    for name in catalog.names:
        items = catalog.by_name.get(name, [])
        item_types = sorted({item.item_type for item in items if item.item_type})
        entries.append({"name": name, "types": item_types[:2]})
    return (
        "你是仓库物资视觉分类器。图片是SAM3分割出的候选物体。\n"
        "本阶段只做快速粗筛：判断候选是否为完整可分类物资，并从目录中选出最可能的1至5个名称。"
        "候选按可能性从高到低排列，必须逐字复制目录名称，不得输出规格或创造名称。\n"
        "只输出紧凑JSON：{\"is_valid_instance\":true,\"candidate_names\":[\"名称1\",\"名称2\"],"
        "\"needs_review\":false}。不要Markdown和解释。\n"
        f"名称目录：{json.dumps(entries, ensure_ascii=False, separators=(',', ':'))}"
    )


def _compact_description(value: str, limit: int = 180) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    marker = "图像特征："
    if marker in text:
        text = text.split(marker, 1)[1].strip()
    return text[:limit]


def build_progressive_detail_prompt(shortlist: list[str], catalog: TextCatalog) -> str:
    variants: list[dict[str, Any]] = []
    for name in shortlist:
        for item in catalog.by_name.get(name, []):
            variants.append(
                {
                    "name": item.name,
                    "spec": item.spec,
                    "type": item.item_type,
                    "visual_description": _compact_description(item.description),
                }
            )
    return (
        "你是仓库物资视觉精排分类器。粗筛候选及其规格、视觉描述如下。\n"
        "请对照当前候选图片，只能从候选中逐字复制一个name和对应spec。"
        "视觉描述是辅助特征，不是绝对事实；应优先依据当前图片可见的形状、结构、颜色、文字和连接方式。"
        "若规格中的尺寸、重量或型号在图片里不可辨认，仍选最接近项但令needs_review=true并降低spec_confidence。\n"
        "只输出一行紧凑JSON，字段为is_valid_instance,name,spec,name_confidence,spec_confidence,"
        "needs_review,reason,visible_evidence；reason和visible_evidence各不超过20个汉字。不要Markdown。\n"
        f"精排候选：{json.dumps(variants, ensure_ascii=False, separators=(',', ':'))}"
    )


def constrain_shortlist(
    parsed: dict[str, Any], catalog: TextCatalog, raw_text: str, limit: int = 5
) -> tuple[list[str], bool, str]:
    error = str(parsed.get("_parse_error", ""))
    raw_candidates = parsed.get("candidate_names", parsed.get("candidates", []))
    if isinstance(raw_candidates, str):
        raw_candidates = [raw_candidates]
    if not isinstance(raw_candidates, list):
        raw_candidates = []
    fallback_name = str(parsed.get("name", "")).strip()
    if fallback_name:
        raw_candidates.insert(0, fallback_name)
    candidates: list[str] = []
    for value in raw_candidates:
        name = str(value).strip()
        if name in catalog.by_name and name not in candidates:
            candidates.append(name)
    if not candidates:
        matches = [(raw_text.find(name), name) for name in catalog.names if name and name in raw_text]
        for _, name in sorted(matches):
            if name not in candidates:
                candidates.append(name)
    candidates = candidates[:limit]
    valid = bool(parsed.get("is_valid_instance", bool(candidates))) and bool(candidates)
    if candidates:
        error = ""
    return candidates, valid, error


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception as exc:
            parse_error = repr(exc)
    else:
        parse_error = "no_json_object"

    salvaged: dict[str, Any] = {"_parse_error": parse_error, "_raw_text": text}
    for key in ("name", "spec", "reason", "visible_evidence"):
        field = re.search(rf'["\']{key}["\']\s*:\s*["\']([^"\']*)', text, flags=re.I)
        if field:
            salvaged[key] = field.group(1).strip()
    for key in ("name_confidence", "spec_confidence", "confidence"):
        field = re.search(rf'["\']{key}["\']\s*:\s*([01](?:\.\d+)?)', text, flags=re.I)
        if field:
            salvaged[key] = float(field.group(1))
    for key in ("is_valid_instance", "needs_review"):
        field = re.search(rf'["\']{key}["\']\s*:\s*(true|false)', text, flags=re.I)
        if field:
            salvaged[key] = field.group(1).lower() == "true"
    candidate_field = re.search(r'["\'](?:candidate_names|candidates)["\']\s*:\s*\[([^\]]*)', text, flags=re.I | re.S)
    if candidate_field:
        salvaged["candidate_names"] = re.findall(r'["\']([^"\']+)["\']', candidate_field.group(1))
    if any(key in salvaged for key in ("name", "spec", "candidate_names")):
        salvaged["_parse_error"] = ""
    return salvaged


def clamp_conf(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except Exception:
        return 0.0


def constrain_name(parsed: dict[str, Any], catalog: TextCatalog, raw_text: str) -> dict[str, Any]:
    parse_error = parsed.get("_parse_error", "")
    raw_name = str(parsed.get("name", "")).strip()
    valid = bool(parsed.get("is_valid_instance", raw_name not in {"", "unknown"}))
    if raw_name not in catalog.by_name:
        if raw_name and raw_name != "unknown":
            parse_error = parse_error or f"name_not_in_catalog:{raw_name}"
        raw_name = ""
    if parse_error:
        valid = bool(raw_name)
    return {
        "is_valid_instance": valid,
        "name": raw_name,
        "name_confidence": clamp_conf(parsed.get("name_confidence", parsed.get("confidence", 0.0))),
        "needs_review": bool(parsed.get("needs_review", True)) or bool(parse_error) or not raw_name,
        "reason": str(parsed.get("reason", parse_error or ""))[:500],
        "visible_evidence": str(parsed.get("visible_evidence", ""))[:500],
        "name_parse_error": parse_error,
        "name_raw_text": raw_text,
    }


def constrain_spec(parsed: dict[str, Any], specs: list[TextCatalogItem], raw_text: str) -> dict[str, Any]:
    parse_error = parsed.get("_parse_error", "")
    allowed = {item.spec for item in specs}
    parsed_spec = parsed.get("spec", "")
    raw_spec = "" if parsed_spec is None else str(parsed_spec).strip()
    if raw_spec in {"review_required", "unknown", "不确定"}:
        raw_spec = ""
    if raw_spec not in allowed:
        if raw_spec:
            parse_error = parse_error or f"spec_not_in_name_candidates:{raw_spec}"
        raw_spec = ""
    return {
        "spec": raw_spec,
        "spec_confidence": clamp_conf(parsed.get("spec_confidence", parsed.get("confidence", 0.0))),
        "needs_review": bool(parsed.get("needs_review", True)) or bool(parse_error) or not raw_spec,
        "spec_reason": str(parsed.get("reason", parse_error or ""))[:500],
        "spec_visible_evidence": str(parsed.get("visible_evidence", ""))[:500],
        "spec_parse_error": parse_error,
        "spec_raw_text": raw_text,
    }


def classify_candidates(args: argparse.Namespace, catalog: TextCatalog, candidates: list[Candidate]) -> None:
    if getattr(args, "classifier_type", "qwen") == "mobileclip2":
        from mobileclip_classifier import classify_mobileclip_candidates
        return classify_mobileclip_candidates(args, catalog, candidates)
    log = getattr(args, "log_callback", None) or (lambda _message: None)
    log(
        f"Qwen classification requested: backend={args.qwen_backend}, "
        f"candidates={len(candidates)}, device={args.device}"
    )
    classifier = getattr(args, "qwen_classifier", None)
    owns_classifier = classifier is None
    if classifier is None:
        classifier = QwenTextClassifier(
            args.qwen_model_dir,
            args.device,
            args.qwen_name_max_new_tokens,
            args.qwen_spec_max_new_tokens,
            args.qwen_backend,
            log,
            not getattr(args, "no_qwen_thinking", False),
        )
    else:
        log("Using preloaded Qwen classifier from WebUI cache.")
    log(f"Qwen backend ready: {classifier.backend_name}")
    for cand in candidates:
        if cand.crop_path is None:
            cand.qwen_decision = {"is_valid_instance": False, "status": "invalid_candidate", "reason": cand.asset_error or "missing crop"}
            continue
        try:
            log(f"Classifying candidate {cand.instance_id} crop={cand.crop_path.name}")
            cand.qwen_decision = classifier.classify(cand.crop_path, catalog, args)
            decision = cand.qwen_decision or {}
            log(
                f"Candidate {cand.instance_id}: name={decision.get('name') or '-'}, "
                f"spec={decision.get('spec') or '-'}, status={decision.get('status') or '-'}"
            )
        except Exception as exc:
            clear_cuda()
            cand.qwen_decision = {
                "is_valid_instance": False,
                "name": "",
                "spec": "",
                "name_confidence": 0.0,
                "spec_confidence": 0.0,
                "needs_review": True,
                "status": "invalid_candidate",
                "reason": f"Qwen classification failed: {exc!r}"[:500],
                "name_raw_text": "",
                "spec_raw_text": "",
            }
            log(f"Candidate {cand.instance_id} failed: {exc!r}")
    if owns_classifier:
        del classifier
        clear_cuda()


def post_dedupe_valid(candidates: list[Candidate]) -> set[str]:
    valid = [c for c in candidates if (c.qwen_decision or {}).get("is_valid_instance")]
    kept: list[Candidate] = []
    for cand in sorted(valid, key=lambda c: ((c.qwen_decision or {}).get("fusion_score", (c.qwen_decision or {}).get("name_confidence", 0.0)), c.sam3_score), reverse=True):
        duplicate = any(
            cand.image_path == old.image_path
            and (bbox_iou(cand.bbox, old.bbox) >= 0.80 or bbox_containment(cand.bbox, old.bbox) >= 0.82)
            for old in kept
        )
        if not duplicate:
            kept.append(cand)
    return {c.instance_id for c in kept}


def row_from_candidate(cand: Candidate, included_ids: set[str]) -> dict[str, Any]:
    decision = cand.qwen_decision or {}
    status = decision.get("status", "auto_spec")
    if not decision.get("is_valid_instance"):
        status = "invalid_candidate"
    return {
        "image": cand.image_path.name,
        "instance_id": cand.instance_id,
        "count_included": cand.instance_id in included_ids,
        "name": decision.get("name", ""),
        "classifier_type": decision.get("classifier_type", "qwen"),
        "classification_confirmed": not decision.get("needs_review", True) and bool(decision.get("is_valid_instance")),
        "top5": decision.get("top5", []),
        "fusion_score": decision.get("fusion_score"),
        "visual_score": decision.get("visual_score"),
        "location_bonus": decision.get("location_bonus"),
        "same_location": bool(decision.get("same_location", False)),
        "low_confidence": bool(decision.get("low_confidence", False)),
        "matched_sample_id": decision.get("matched_sample_id", ""),
        "prototype_source": decision.get("prototype_source", ""),
        "spec": decision.get("spec", ""),
        "status": status,
        "name_confidence": round(float(decision.get("name_confidence", 0.0)), 4),
        "spec_confidence": round(float(decision.get("spec_confidence", 0.0)), 4),
        "sam3_prompt": cand.prompt,
        "sam3_score": round(cand.sam3_score, 4),
        "area_ratio": round(cand.area_ratio, 5),
        "bbox": [int(v) for v in cand.bbox],
        "crop_path": portable_output_path(cand.crop_path),
        "mask_path": portable_output_path(cand.mask_path),
        "needs_review": bool(decision.get("needs_review", True)),
        "name_reason": decision.get("reason", ""),
        "name_visible_evidence": decision.get("visible_evidence", ""),
        "spec_reason": decision.get("spec_reason", ""),
        "spec_visible_evidence": decision.get("spec_visible_evidence", ""),
        "name_parse_error": decision.get("name_parse_error", ""),
        "spec_parse_error": decision.get("spec_parse_error", ""),
        "name_raw_text": decision.get("name_raw_text", ""),
        "spec_raw_text": decision.get("spec_raw_text", ""),
    }


def annotate_images(paths: list[Path], rows: list[dict[str, Any]], output_dir: Path) -> None:
    rows_by_image: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_image.setdefault(row["image"], []).append(row)
    for path in paths:
        image = read_image(path)
        canvas = image.copy()
        for row in rows_by_image.get(path.name, []):
            x1, y1, x2, y2 = row["bbox"]
            color = (0, 180, 255) if row["count_included"] else (80, 80, 80)
            mask_path = Path(row["mask_path"]) if row.get("mask_path") else None
            if mask_path and not mask_path.is_absolute():
                mask_path = repo_root() / mask_path
            if mask_path and mask_path.exists():
                mask = read_image(mask_path)
                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                overlay = canvas.copy()
                overlay[mask > 0] = color
                canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
            label = f"{row['name'] or 'unknown'} | {row['status']} | {row['name_confidence']:.2f}"
            cv2.putText(canvas, label, (x1, max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
        write_image(output_dir / "annotations" / path.name, canvas)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_workbook(path: Path, rows: list[dict[str, Any]], catalog: TextCatalog) -> None:
    wb = Workbook()
    detail = wb.active
    detail.title = "照片明细"
    headers = [
        "image",
        "instance_id",
        "count_included",
        "name",
        "spec",
        "status",
        "name_confidence",
        "classifier_type",
        "classification_confirmed",
        "fusion_score",
        "prototype_source",
        "top5",
        "catalog_candidates",
        "spec_confidence",
        "sam3_prompt",
        "sam3_score",
        "bbox",
        "crop_path",
        "mask_path",
        "name_reason",
        "spec_reason",
        "name_visible_evidence",
        "spec_visible_evidence",
    ]
    detail.append(headers)
    for row in rows:
        detail.append([json.dumps(row.get(h, []), ensure_ascii=False) if h in {"bbox", "top5", "catalog_candidates"} else row.get(h, "") for h in headers])

    summary = wb.create_sheet("物资汇总")
    summary.append(["name", "spec", "status", "count", "avg_name_confidence", "avg_spec_confidence"])
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["count_included"]:
            grouped.setdefault((row["name"], row["spec"], row["status"]), []).append(row)
    for (name, spec, status), group in sorted(grouped.items()):
        summary.append([
            name,
            spec,
            status,
            len(group),
            sum(float(row["name_confidence"]) for row in group) / max(1, len(group)),
            sum(float(row["spec_confidence"]) for row in group) / max(1, len(group)),
        ])

    review = wb.create_sheet("待复核")
    review.append(headers)
    for row in rows:
        if row["status"] != "auto_spec":
            review.append([json.dumps(row.get(h, []), ensure_ascii=False) if h in {"bbox", "top5", "catalog_candidates"} else row.get(h, "") for h in headers])

    catalog_ws = wb.create_sheet("文字目录")
    catalog_ws.append(["item_id", "row", "type", "name", "spec", "spec_tokens", "location", "inventory_quantity", "photo_cells"])
    for item in catalog.items:
        catalog_ws.append([item.item_id, item.row, item.item_type, item.name, item.spec, ",".join(item.spec_tokens), item.location, item.inventory_quantity, ",".join(item.photo_cells)])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def gpu_stats() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    return {
        "cuda_available": True,
        "device": torch.cuda.get_device_name(0),
        "allocated_mb": round(torch.cuda.memory_allocated(0) / 1024 / 1024, 2),
        "reserved_mb": round(torch.cuda.memory_reserved(0) / 1024 / 1024, 2),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated(0) / 1024 / 1024, 2),
    }


def main() -> int:
    configure_runtime_env()
    args = parse_args()
    for key in ("catalog_xlsx", "image", "output_dir", "sam3_model_dir", "qwen_model_dir", "mobileclip_model_dir", "mobileclip_cache_dir"):
        path = getattr(args, key)
        if not path.is_absolute():
            setattr(args, key, repo_root() / path)
    if args.depth_image is not None and not args.depth_image.is_absolute():
        args.depth_image = repo_root() / args.depth_image
    start = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("annotations", "crops", "masks"):
        (args.output_dir / name).mkdir(parents=True, exist_ok=True)

    paths = image_paths(args.image, args.max_images)
    catalog = build_text_catalog(args.catalog_xlsx, args.sheet_name)
    save_text_catalog(catalog, args.output_dir / "text_catalog.json")
    candidates, sam_stats = collect_sam3_candidates(args, paths)
    write_candidate_assets(candidates, args.output_dir)
    classify_candidates(args, catalog, candidates)

    included_ids = post_dedupe_valid(candidates)
    rows = [row_from_candidate(cand, included_ids) for cand in candidates]
    attach_catalog_candidates(rows, catalog)
    write_jsonl(args.output_dir / "text_prompt_detections.jsonl", rows)
    write_workbook(args.output_dir / "text_prompt_count.xlsx", rows, catalog)
    annotate_images(paths, rows, args.output_dir)

    manifest = {
        "status": "complete",
        "mode": "sam3_crop_qwen35_text_prompt_only",
        "images": len(paths),
        "catalog_items": len(catalog.items),
        "unique_names": len(catalog.names),
        "detections": len(rows),
        "counted_instances": sum(1 for row in rows if row["count_included"]),
        "review_required": sum(1 for row in rows if row["count_included"] and row["status"] != "auto_spec"),
        "invalid_candidates": sum(1 for row in rows if row["status"] == "invalid_candidate"),
        "seconds": round(time.time() - start, 2),
        "sam3_prompts": [p.strip() for p in args.sam3_prompts.split(",") if p.strip()],
        "sam3_long_side": args.sam3_long_side,
        "uses_siglip": False,
        "uses_reference_images": False,
        "qwen_model_dir": portable_output_path(args.qwen_model_dir),
        "qwen_backend": args.qwen_backend,
        "qwen_int8": args.qwen_backend == "transformers" and args.device != "cpu",
        "gpu": gpu_stats(),
        **sam_stats,
    }
    (args.output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
