from __future__ import annotations

import argparse
import json
import io
import math
import os
import re
import sys
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
COUNT_APP = APP_DIR.parent / "inventory_count_app"
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(COUNT_APP))

from inventory_count.env import configure_runtime_env, repo_root
from run_text_prompt_count import (
    Candidate,
    TextCatalog,
    annotate_images,
    attach_catalog_candidates,
    build_text_catalog,
    clear_cuda,
    classify_candidates,
    collect_sam3_candidates,
    constrain_shortlist,
    gpu_stats,
    parse_json_object,
    post_dedupe_valid,
    read_image,
    resize_long_side,
    row_from_candidate,
    save_text_catalog,
    write_candidate_assets,
    write_image,
    write_jsonl,
    write_workbook,
    QwenTextClassifier,
    SAM3ConceptAdapter,
)
from depth_roi import (
    DepthRoiResult,
    find_paired_depth_path,
    infer_location_and_layer,
    resolve_location_in_directory,
    scan_batch_directory,
)


configure_runtime_env()

STATIC_DIR = APP_DIR / "web" / "static"
CONFIG_PATH = APP_DIR / "webui_config.json"
UPLOAD_DIR = repo_root() / "outputs" / "webui_uploads"
DEFAULT_OUTPUT_DIR = repo_root() / "outputs" / "webui_runs"


DEFAULT_CONFIG: dict[str, Any] = {
    "catalog_xlsx": "data/密集库1-8库.xlsx",
    "image_path": "test/2026-11-11-2_相机/2.1.1.png",
    "output_dir": "outputs/webui_runs",
    "sheet_name": "Sheet2",
    "sam3_model_dir": "models/sam3/facebook_sam3",
    "sam3_prompts": "equipment,package",
    "sam3_threshold": 0.15,
    "sam3_mask_threshold": 0.5,
    "sam3_long_side": 1600,
    "min_area_ratio": 0.002,
    "max_area_ratio": 0.85,
    "dedupe_iou": 0.80,
    "dedupe_containment": 0.98,
    "qwen_model_dir": "models/qwen/Qwen3-VL-2B-Instruct",
    "qwen_backend": "transformers",
    "classifier_type": "mobileclip2",
    "mobileclip_model_dir": "models/mobileclip2/MobileCLIP2-S4",
    "mobileclip_cache_dir": ".cache/mobileclip2",
    "mobileclip_alpha": 0.5,
    "label_sheet_xlsx": "data/labeling_sheet.xlsx",
    "label_crops_dir": "data/label_crops_white",
    "mobileclip_low_conf_threshold": 0.75,
    "mobileclip_location_boost": 0.05,
    "siliconflow_base_url": "https://api.siliconflow.cn/v1",
    "siliconflow_model": "Qwen/Qwen3.6-35B-A3B",
    "qwen_enable_thinking": False,
    "qwen_name_max_new_tokens": 128,
    "qwen_spec_max_new_tokens": 160,
    "qwen_end2end_max_new_tokens": 640,
    "qwen_end2end_long_side": 768,
    "name_confidence_threshold": 0.45,
    "spec_confidence_threshold": 0.65,
    "device": "cuda",
    "max_candidates": 0,
    "use_depth_roi": True,
    "depth_path": "",
    "location_hint": "",
    "batch_dir": "data/2026-11-11-2",
    "change_before_dir": "test/2026-11-18-1_相机",
    "change_after_dir": "test/2026-11-18-2_相机",
    "preload_qwen_on_startup": False,
    "preload_sam_on_startup": False,
}


class SessionState:
    def __init__(self) -> None:
        self.config: dict[str, Any] = dict(DEFAULT_CONFIG)
        self.catalog: TextCatalog | None = None
        self.catalog_path: Path | None = None
        self.image_path: Path | None = None
        self.depth_path: Path | None = None
        self.sam_image_signature: tuple[str, int, int] | None = None
        self.output_dir: Path | None = None
        self.candidates: list[Candidate] = []
        self.rows: list[dict[str, Any]] = []
        self.status: str = "idle"
        self.last_error: str = ""
        self.logs: deque[str] = deque(maxlen=500)
        self.qwen_classifier: QwenTextClassifier | None = None
        self.qwen_cache_key: tuple[Any, ...] | None = None
        self.qwen_preload_status: str = "not_loaded"
        self.qwen_lock = threading.Lock()
        self.sam3_adapter: SAM3ConceptAdapter | None = None
        self.sam3_cache_key: tuple[Any, ...] | None = None
        self.sam3_preload_status: str = "not_loaded"
        self.sam3_lock = threading.Lock()
        self.sam_run_lock = threading.Lock()
        self.qwen_run_lock = self.sam_run_lock  # One atomic GPU operation gate.
        self.allowed_roots: set[Path] = set()


SESSION = SessionState()
app = FastAPI(title="Inventory Reasoning WebUI")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def log_event(message: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    SESSION.logs.append(line)
    print(line, flush=True)


@app.on_event("startup")
def app_startup() -> None:
    SESSION.config = load_config()
    log_event("WebUI startup complete. Loading default catalog in serial mode.")
    load_catalog_from_config(SESSION.config)


class ConfigPayload(BaseModel):
    config: dict[str, Any]


class SamRunPayload(BaseModel):
    config: dict[str, Any] | None = None


class QwenPayload(BaseModel):
    selected_ids: list[str]
    config: dict[str, Any] | None = None


class EndToEndPayload(BaseModel):
    config: dict[str, Any] | None = None


class InventoryPresencePayload(BaseModel):
    inventory: dict[str, Any]
    threshold: float = 0.25
    config: dict[str, Any] | None = None


class SavePayload(BaseModel):
    rows: list[dict[str, Any]]
    config: dict[str, Any] | None = None


class BatchScanPayload(BaseModel):
    batch_dir: str


class PhotoChangeResolvePayload(BaseModel):
    location: str
    before_dir: str = ""
    after_dir: str = ""
    use_depth_roi: bool = True


PATH_KEYS = ("catalog_xlsx", "image_path", "depth_path", "output_dir", "sam3_model_dir",
             "qwen_model_dir", "mobileclip_model_dir", "mobileclip_cache_dir",
             "label_sheet_xlsx", "label_crops_dir")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root() / path


def image_signature(path: Path) -> tuple[str, int, int]:
    resolved = path.resolve()
    stat = resolved.stat()
    return str(resolved), stat.st_size, stat.st_mtime_ns


def portable_path(value: str | Path) -> str:
    path = Path(value)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(repo_root().resolve()).as_posix()
    except ValueError:
        return str(path)


def load_config() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            merged = {**DEFAULT_CONFIG, **saved}
            return {key: portable_path(value) if key in PATH_KEYS and value else value
                    for key, value in merged.items()}
        except Exception:
            return dict(DEFAULT_CONFIG)
    return dict(DEFAULT_CONFIG)


def public_config(config: dict[str, Any]) -> dict[str, Any]:
    safe = dict(config)
    safe.pop("siliconflow_api_key", None)
    safe["siliconflow_api_key_configured"] = bool(os.environ.get("SILICONFLOW_API_KEY", "").strip())
    return safe


def save_config(config: dict[str, Any]) -> dict[str, Any]:
    incoming = dict(config)
    api_key = str(incoming.pop("siliconflow_api_key", "") or "").strip()
    incoming.pop("siliconflow_api_key_configured", None)
    if api_key:
        os.environ["SILICONFLOW_API_KEY"] = api_key
    merged = {**DEFAULT_CONFIG, **incoming}
    for key in PATH_KEYS:
        if merged.get(key):
            merged[key] = portable_path(merged[key])
    os.environ["SILICONFLOW_BASE_URL"] = str(merged["siliconflow_base_url"]).strip().rstrip("/")
    os.environ["SILICONFLOW_MODEL"] = str(merged["siliconflow_model"]).strip()
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    SESSION.config = merged
    return merged


def load_catalog_from_config(config: dict[str, Any]) -> TextCatalog | None:
    path_value = str(config.get("catalog_xlsx") or "").strip()
    if not path_value:
        log_event("Default catalog skipped: catalog_xlsx is empty.")
        return None
    path = project_path(path_value)
    sheet_name = str(config.get("sheet_name") or "Sheet1")
    try:
        catalog = build_text_catalog(path, sheet_name)
    except Exception as exc:
        SESSION.last_error = repr(exc)
        log_event(f"Default catalog load failed: {exc!r}")
        return None
    SESSION.catalog = catalog
    SESSION.catalog_path = path
    SESSION.config = {**SESSION.config, "catalog_xlsx": portable_path(path), "sheet_name": sheet_name}
    try:
        save_text_catalog(catalog, current_output_dir() / "text_catalog.json")
    except Exception as exc:
        log_event(f"Catalog cache write failed: {exc!r}")
    log_event(f"Default catalog loaded: {path} items={len(catalog.items)} unique_names={len(catalog.names)}")
    return catalog


def safe_upload_name(name: str) -> str:
    keep = "".join(ch if ch.isalnum() or ch in "._-()" else "_" for ch in name)
    return keep.strip("._") or "upload"


def write_upload(file: UploadFile, subdir: str) -> Path:
    target_dir = UPLOAD_DIR / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{int(time.time() * 1000)}_{safe_upload_name(file.filename or 'upload')}"
    target.write_bytes(file.file.read())
    return target


def artifact_url(path: Path | str | None, version: str | int | None = None) -> str:
    if not path:
        return ""
    url = f"/api/artifact?path={quote(portable_path(path))}"
    if version is not None:
        url += f"&v={quote(str(version))}"
    return url


def ensure_artifact_path(path_value: str) -> Path:
    path = project_path(path_value).resolve()
    roots = [repo_root().resolve(), UPLOAD_DIR.resolve(), *SESSION.allowed_roots]
    if not any(path == root or root in path.parents for root in roots):
        raise HTTPException(status_code=403, detail="Path is outside allowed workspace roots")
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    return path


def args_from_config(config: dict[str, Any], output_dir: Path) -> SimpleNamespace:
    merged = {**SESSION.config, **(config or {})}
    alpha = float(merged.get("mobileclip_alpha", 0.5))
    if not 0 <= alpha <= 1:
        raise HTTPException(400, "MobileCLIP alpha must be between 0 and 1")
    api_key = str(merged.pop("siliconflow_api_key", "") or "").strip()
    if api_key:
        os.environ["SILICONFLOW_API_KEY"] = api_key
    siliconflow_base_url = str(merged.get("siliconflow_base_url", DEFAULT_CONFIG["siliconflow_base_url"])).strip().rstrip("/")
    siliconflow_model = str(merged.get("siliconflow_model", DEFAULT_CONFIG["siliconflow_model"])).strip()
    os.environ["SILICONFLOW_BASE_URL"] = siliconflow_base_url
    os.environ["SILICONFLOW_MODEL"] = siliconflow_model
    label_sheet_val = str(merged.get("label_sheet_xlsx", DEFAULT_CONFIG["label_sheet_xlsx"]) or "").strip()
    label_crops_val = str(merged.get("label_crops_dir", DEFAULT_CONFIG["label_crops_dir"]) or "").strip()
    return SimpleNamespace(
        classifier_type=str(merged.get("classifier_type", DEFAULT_CONFIG["classifier_type"])),
        mobileclip_model_dir=project_path(merged.get("mobileclip_model_dir", DEFAULT_CONFIG["mobileclip_model_dir"])),
        mobileclip_cache_dir=project_path(merged.get("mobileclip_cache_dir", DEFAULT_CONFIG["mobileclip_cache_dir"])),
        mobileclip_alpha=alpha,
        label_sheet_xlsx=project_path(label_sheet_val) if label_sheet_val else None,
        label_crops_dir=project_path(label_crops_val) if label_crops_val else None,
        mobileclip_low_conf_threshold=float(merged.get("mobileclip_low_conf_threshold", DEFAULT_CONFIG["mobileclip_low_conf_threshold"])),
        mobileclip_location_boost=float(merged.get("mobileclip_location_boost", DEFAULT_CONFIG["mobileclip_location_boost"])),
        location_hint=str(merged.get("location_hint") or "").strip(),
        sam3_model_dir=project_path(merged["sam3_model_dir"]),
        sam3_prompts=str(merged["sam3_prompts"]),
        sam3_threshold=float(merged["sam3_threshold"]),
        sam3_mask_threshold=float(merged["sam3_mask_threshold"]),
        sam3_long_side=int(merged.get("sam3_long_side", 1600)),
        min_area_ratio=float(merged["min_area_ratio"]),
        max_area_ratio=float(merged["max_area_ratio"]),
        dedupe_iou=float(merged["dedupe_iou"]),
        dedupe_containment=float(merged["dedupe_containment"]),
        max_candidates=int(merged.get("max_candidates", 0)),
        preload_qwen_on_startup=bool(merged.get("preload_qwen_on_startup", True)),
        preload_sam_on_startup=bool(merged.get("preload_sam_on_startup", True)),
        qwen_model_dir=project_path(merged["qwen_model_dir"]),
        qwen_backend=str(merged.get("qwen_backend", "transformers")),
        siliconflow_base_url=siliconflow_base_url,
        siliconflow_model=siliconflow_model,
        qwen_enable_thinking=bool(merged.get("qwen_enable_thinking", True)),
        no_qwen_thinking=not bool(merged.get("qwen_enable_thinking", True)),
        qwen_name_max_new_tokens=int(merged["qwen_name_max_new_tokens"]),
        qwen_spec_max_new_tokens=int(merged["qwen_spec_max_new_tokens"]),
        qwen_end2end_max_new_tokens=int(merged.get("qwen_end2end_max_new_tokens", 1024)),
        qwen_end2end_long_side=int(merged.get("qwen_end2end_long_side", 0)),
        name_confidence_threshold=float(merged["name_confidence_threshold"]),
        spec_confidence_threshold=float(merged["spec_confidence_threshold"]),
        device=str(merged["device"]),
        use_depth_roi=bool(merged.get("use_depth_roi", True)),
        depth_image=(
            project_path(merged["depth_path"])
            if bool(merged.get("use_depth_roi", True)) and str(merged.get("depth_path") or "").strip()
            else (SESSION.depth_path if bool(merged.get("use_depth_roi", True)) else None)
        ),
        location=str(merged.get("location_hint") or "").strip(),
        output_dir=output_dir,
    )


def sam3_cache_key(args: SimpleNamespace) -> tuple[Any, ...]:
    return (
        str(Path(args.sam3_model_dir).resolve()),
        args.device,
    )


def ensure_sam_loaded(args: SimpleNamespace, force: bool = False) -> SAM3ConceptAdapter:
    key = sam3_cache_key(args)
    with SESSION.sam3_lock:
        if not force and SESSION.sam3_adapter is not None and SESSION.sam3_cache_key == key:
            SESSION.sam3_preload_status = "ready"
            log_event(f"SAM cache hit: model={args.sam3_model_dir}")
            return SESSION.sam3_adapter

        if SESSION.sam3_adapter is not None:
            log_event("SAM cache invalidated; replacing loaded adapter.")
            SESSION.sam3_adapter = None
            SESSION.sam3_cache_key = None

        SESSION.sam3_preload_status = "loading"
        log_event(f"SAM preload started: model={args.sam3_model_dir}, device={args.device}")
        try:
            adapter = SAM3ConceptAdapter(
                model_dir=str(args.sam3_model_dir),
                device=None if args.device == "auto" else args.device,
            )
        except Exception as exc:
            SESSION.sam3_preload_status = "failed"
            SESSION.last_error = repr(exc)
            log_event(f"SAM preload failed: {exc!r}")
            raise

        SESSION.sam3_adapter = adapter
        SESSION.sam3_cache_key = key
        SESSION.sam3_preload_status = "ready"
        log_event("SAM preload complete.")
        return adapter


def start_sam_preload(config: dict[str, Any] | None = None, force: bool = False) -> None:
    merged = {**SESSION.config, **(config or {})}
    if not bool(merged.get("preload_sam_on_startup", True)):
        SESSION.sam3_preload_status = "disabled"
        log_event("SAM preload disabled by config.")
        return

    def worker() -> None:
        try:
            output_dir = current_output_dir(merged)
            args = args_from_config(merged, output_dir)
            with SESSION.sam_run_lock:
                release_cached_models()
                ensure_sam_loaded(args, force=force)
        except Exception:
            pass

    threading.Thread(target=worker, name="sam-preload", daemon=True).start()


def qwen_cache_key(args: SimpleNamespace) -> tuple[Any, ...]:
    if args.qwen_backend == "siliconflow":
        return (
            args.qwen_backend,
            args.siliconflow_base_url,
            args.siliconflow_model,
            int(args.qwen_name_max_new_tokens),
            int(args.qwen_spec_max_new_tokens),
            bool(args.qwen_enable_thinking),
        )
    return (
        str(Path(args.qwen_model_dir).resolve()),
        args.qwen_backend,
        args.siliconflow_base_url,
        args.siliconflow_model,
        args.device,
        int(args.qwen_name_max_new_tokens),
        int(args.qwen_spec_max_new_tokens),
        bool(args.qwen_enable_thinking),
    )


def ensure_qwen_loaded(args: SimpleNamespace, force: bool = False) -> QwenTextClassifier:
    key = qwen_cache_key(args)
    model_label = args.siliconflow_model if args.qwen_backend == "siliconflow" else str(args.qwen_model_dir)
    with SESSION.qwen_lock:
        if not force and SESSION.qwen_classifier is not None and SESSION.qwen_cache_key == key:
            SESSION.qwen_preload_status = "ready"
            log_event(f"Qwen cache hit: backend={SESSION.qwen_classifier.backend_name}, model={model_label}")
            return SESSION.qwen_classifier

        if SESSION.qwen_classifier is not None:
            log_event("Qwen cache invalidated; replacing loaded classifier.")
            SESSION.qwen_classifier = None
            SESSION.qwen_cache_key = None

        SESSION.qwen_preload_status = "loading"
        log_event(
            f"Qwen preload started: backend={args.qwen_backend}, model={model_label}, "
            f"device={args.device}, thinking={args.qwen_enable_thinking}"
        )
        try:
            classifier = QwenTextClassifier(
                args.qwen_model_dir,
                args.device,
                args.qwen_name_max_new_tokens,
                args.qwen_spec_max_new_tokens,
                args.qwen_backend,
                log_event,
                args.qwen_enable_thinking,
            )
        except Exception as exc:
            SESSION.qwen_preload_status = "failed"
            SESSION.last_error = repr(exc)
            log_event(f"Qwen preload failed: {exc!r}")
            raise

        SESSION.qwen_classifier = classifier
        SESSION.qwen_cache_key = key
        SESSION.qwen_preload_status = "ready"
        log_event(f"Qwen preload complete: backend={classifier.backend_name}")
        return classifier


def start_qwen_preload(config: dict[str, Any] | None = None, force: bool = False) -> None:
    merged = {**SESSION.config, **(config or {})}
    if not bool(merged.get("preload_qwen_on_startup", True)):
        SESSION.qwen_preload_status = "disabled"
        log_event("Qwen preload disabled by config.")
        return

    def worker() -> None:
        try:
            output_dir = current_output_dir(merged)
            args = args_from_config(merged, output_dir)
            with SESSION.qwen_run_lock:
                release_cached_models()
                ensure_qwen_loaded(args, force=force)
        except Exception:
            pass

    threading.Thread(target=worker, name="qwen-preload", daemon=True).start()


def start_model_preload(config: dict[str, Any] | None = None, force: bool = False) -> None:
    merged = {**SESSION.config, **(config or {})}

    def worker() -> None:
        output_dir = current_output_dir(merged)
        args = args_from_config(merged, output_dir)
        log_event("Model preload sequence started: Qwen first, then SAM.")
        if bool(merged.get("preload_qwen_on_startup", True)):
            try:
                ensure_qwen_loaded(args, force=force)
            except Exception:
                pass
        else:
            SESSION.qwen_preload_status = "disabled"
            log_event("Qwen preload disabled by config.")

        if bool(merged.get("preload_sam_on_startup", True)):
            try:
                ensure_sam_loaded(args, force=force)
            except Exception:
                pass
        else:
            SESSION.sam3_preload_status = "disabled"
            log_event("SAM preload disabled by config.")
        log_event(
            f"Model preload sequence finished: qwen={SESSION.qwen_preload_status}, "
            f"sam={SESSION.sam3_preload_status}"
        )

    threading.Thread(target=worker, name="model-preload", daemon=True).start()


def current_output_dir(config: dict[str, Any] | None = None) -> Path:
    merged = {**SESSION.config, **(config or {})}
    out = project_path(merged.get("output_dir") or DEFAULT_OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    return out


def candidate_to_json(cand: Candidate) -> dict[str, Any]:
    version = int(time.time() * 1000)
    return {
        "instance_id": cand.instance_id,
        "image": cand.image_path.name,
        "prompt": cand.prompt,
        "sam3_score": round(cand.sam3_score, 4),
        "area_ratio": round(cand.area_ratio, 5),
        "bbox": [int(v) for v in cand.bbox],
        "crop_path": portable_path(cand.crop_path) if cand.crop_path else "",
        "mask_path": portable_path(cand.mask_path) if cand.mask_path else "",
        "crop_url": artifact_url(cand.crop_path, version),
        "raw_crop_url": artifact_url(cand.raw_crop_path, version),
        "asset_error": cand.asset_error,
        "mask_url": artifact_url(cand.mask_path, version),
        "selected": True,
    }


def catalog_to_json(catalog: TextCatalog) -> dict[str, Any]:
    specs_by_name = {
        name: [
            {
                "item_id": item.item_id,
                "spec": item.spec,
                "spec_tokens": item.spec_tokens,
                "item_type": item.item_type,
                "row": item.row,
                "location": item.location,
                "inventory_quantity": item.inventory_quantity,
                "photo_cells": item.photo_cells,
            }
            for item in items
        ]
        for name, items in catalog.by_name.items()
    }
    return {
        "items": [asdict(item) for item in catalog.items],
        "names": catalog.names,
        "names_by_type": catalog.names_by_type,
        "specs_by_name": specs_by_name,
        "counts": {"items": len(catalog.items), "unique_names": len(catalog.names)},
    }


def catalog_preview(catalog: TextCatalog, limit: int = 2000) -> list[dict[str, Any]]:
    return [
        {
            "row": item.row,
            "name": item.name,
            "spec": item.spec,
            "item_type": item.item_type,
            "location": item.location,
            "inventory_quantity": item.inventory_quantity,
            "photo_cells": item.photo_cells,
        }
        for item in catalog.items[:limit]
    ]


def draw_sam_overlay(
    image_path: Path,
    candidates: list[Candidate],
    output_dir: Path,
    roi_result: DepthRoiResult | None = None,
) -> Path:
    image = read_image(image_path)
    canvas = image.copy()
    if roi_result is not None and roi_result.roi_mask.shape[:2] == canvas.shape[:2]:
        fg_keep = (roi_result.roi_mask > 0)[:, :, None]
        canvas = (canvas.astype(np.float32) * (0.32 + 0.68 * fg_keep)).astype(np.uint8)
        wx1, wy1, wx2, wy2 = roi_result.bay_window
        cv2.rectangle(canvas, (wx1, wy1), (wx2, wy2), (255, 255, 0), 2)
        contours, _ = cv2.findContours(roi_result.roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (0, 255, 255), 3)
    colors = [(0, 180, 255), (0, 255, 0), (255, 0, 255), (0, 128, 255), (255, 128, 0)]
    for idx, cand in enumerate(candidates):
        color = colors[idx % len(colors)]
        overlay = canvas.copy()
        overlay[cand.mask > 0] = color
        canvas = cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0)
        x1, y1, x2, y2 = cand.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        cv2.putText(canvas, str(idx + 1), (x1, max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    out = output_dir / f"sam_overlay_{int(time.time() * 1000)}.jpg"
    write_image(out, canvas)
    return out


def parse_json_payload(text: str) -> tuple[list[dict[str, Any]], str]:
    raw = text.strip()
    candidates = []
    if raw.startswith("["):
        candidates.append(raw)
    candidates.extend(re.findall(r"\[[\s\S]*\]", raw))
    candidates.extend(re.findall(r"\{[\s\S]*\}", raw))
    for payload in candidates:
        try:
            parsed = json.loads(payload)
        except Exception:
            continue
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)], ""
        if isinstance(parsed, dict):
            detections = parsed.get("detections") or parsed.get("items") or parsed.get("objects") or []
            if isinstance(detections, list):
                return [x for x in detections if isinstance(x, dict)], ""
    return [], "json_parse_failed"


def clamp_float(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except Exception:
        return 0.0


def clamp_bbox(value: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [int(round(float(v))) for v in value]
    except Exception:
        return None
    x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
    y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def _build_end2end_prompt_legacy(catalog: TextCatalog, width: int, height: int) -> str:
    names = sorted(catalog.by_name)
    return (
        "你是仓库物资盘点识别模型。请直接分析整张图片，找出图中的每个可见物资实例。\n"
        f"图片原始尺寸为 width={width}, height={height}。bbox 必须使用原图像素坐标 [x1,y1,x2,y2]。\n"
        "只能从下面 Excel 物资名称目录中选择 name，不能创造目录外名称。\n"
        "规格型号很难从整图判断；除非图中文字清楚且完全确定，否则 spec 置为空字符串，status='spec_review_required'，needs_review=true。\n"
        "如果物体不确定或 bbox 不完整，is_valid_instance=false 或 needs_review=true。\n"
        "只输出 JSON，不要 Markdown，不要解释。输出格式为数组，每个对象字段固定为："
        "is_valid_instance,bbox,name,spec,name_confidence,spec_confidence,count_included,needs_review,status,reason,visible_evidence。\n"
        f"Excel物资名称目录：{json.dumps(names, ensure_ascii=False)}"
    )


def build_end2end_shortlist_prompt(catalog: TextCatalog, width: int, height: int) -> str:
    entries = []
    for name in catalog.names:
        items = catalog.by_name.get(name, [])
        item_types = sorted({item.item_type for item in items if item.item_type})
        entries.append({"name": name, "types": item_types[:2]})
    return (
        "你是仓库物资整图类别粗筛器。本阶段不要定位、不要输出坐标，只判断整张图片中可能出现了哪些物资类别。\n"
        "从目录中选出1至12个可能名称，覆盖图中所有可见物资类型，按可能性排序，必须逐字复制目录名称。"
        "不要判断规格，不要创造名称。\n"
        "只输出紧凑JSON对象：{\"is_valid_instance\":true,\"candidate_names\":[\"名称1\",\"名称2\"]}。"
        "不要Markdown、解释、坐标或额外数组。\n"
        f"名称目录：{json.dumps(entries, ensure_ascii=False, separators=(',', ':'))}"
    )


def extract_end2end_shortlist(detections: list[dict[str, Any]], catalog: TextCatalog, limit: int = 12) -> list[str]:
    names: list[str] = []
    for detection in detections:
        candidates = detection.get("candidate_names", detection.get("candidates", []))
        if isinstance(candidates, str):
            candidates = [candidates]
        if not isinstance(candidates, list):
            candidates = []
        fallback = str(detection.get("name", "") or "").strip()
        if fallback:
            candidates.insert(0, fallback)
        for value in candidates:
            name = str(value).strip()
            if name in catalog.by_name and name not in names:
                names.append(name)
            if len(names) >= limit:
                return names
    return names


def build_end2end_prompt(
    catalog: TextCatalog,
    width: int,
    height: int,
    shortlist: list[str],
    coarse_detections: list[dict[str, Any]],
) -> str:
    variants = []
    for name in shortlist:
        for item in catalog.by_name.get(name, []):
            description = re.sub(r"\s+", " ", str(item.description or "")).strip()
            if "图像特征：" in description:
                description = description.split("图像特征：", 1)[1].strip()
            variants.append(
                {
                    "name": item.name,
                    "spec": item.spec,
                    "type": item.item_type,
                    "visual_description": description[:180],
                }
            )
    return (
        "你是仓库物资整图精排检测器。请定位图中每个可见物资，并使用候选规格和视觉描述完成最终分类。\n"
        f"图像尺寸为width={width},height={height}，bbox必须使用该图像像素坐标[x1,y1,x2,y2]。"
        "每个相互分离的物体应单独输出一个紧致检测框，不要把多个物体合成一个框。\n"
        "name和spec必须从精排候选中逐字复制，不得创造。视觉描述仅作辅助，应以当前图像可见结构为准。"
        "尺寸、重量或型号看不清时，选择最接近规格但令needs_review=true并降低spec_confidence。\n"
        "只输出JSON数组，每项字段固定为is_valid_instance,bbox,name,spec,name_confidence,spec_confidence,"
        "count_included,needs_review,status,reason,visible_evidence。reason和visible_evidence各不超过20个汉字。不要Markdown。\n"
        f"粗检测：{json.dumps(coarse_detections, ensure_ascii=False, separators=(',', ':'))}\n"
        f"精排候选：{json.dumps(variants, ensure_ascii=False, separators=(',', ':'))}"
    )


def normalize_end2end_rows(
    detections: list[dict[str, Any]],
    raw_text: str,
    catalog: TextCatalog,
    image_path: Path,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], Path]:
    image = read_image(image_path)
    height, width = image.shape[:2]
    run_id = int(time.time() * 1000)
    rows: list[dict[str, Any]] = []
    annotated = image.copy()
    for idx, det in enumerate(detections):
        bbox = clamp_bbox(det.get("bbox"), width, height)
        raw_name = str(det.get("name", "") or "").strip()
        raw_spec = str(det.get("spec", "") or "").strip()
        name = raw_name if raw_name in catalog.by_name else ""
        specs = {item.spec for item in catalog.by_name.get(name, [])}
        spec = raw_spec if raw_spec in specs else ""
        valid = bool(det.get("is_valid_instance", True)) and bbox is not None and bool(name)
        needs_review = bool(det.get("needs_review", True))
        status = str(det.get("status", "") or "").strip() or "auto_spec"
        if status.lower() in {"valid", "ok", "complete", "completed"}:
            status = "auto_spec"
        name_parse_error = "" if name else f"name_not_in_catalog:{raw_name}" if raw_name else "missing_name"
        spec_parse_error = ""
        if name and raw_spec and not spec:
            spec_parse_error = f"spec_not_in_name_candidates:{raw_spec}"
        if not valid:
            status = "invalid_candidate"
            needs_review = True
        elif not spec or spec_parse_error:
            status = "spec_review_required"
            needs_review = True
        elif needs_review and status == "auto_spec":
            status = "review_required"
        x1, y1, x2, y2 = bbox or (0, 0, 0, 0)
        mask_path = ""
        crop_path = ""
        if bbox:
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[y1:y2, x1:x2] = 255
            crop = image[y1:y2, x1:x2]
            mask_file = output_dir / "masks" / f"end2end_{run_id}_{idx:04d}.png"
            crop_file = output_dir / "crops" / f"end2end_{run_id}_{idx:04d}.jpg"
            write_image(mask_file, mask)
            write_image(crop_file, crop)
            mask_path = portable_path(mask_file)
            crop_path = portable_path(crop_file)
            color = (0, 180, 255) if valid else (80, 80, 80)
            overlay = annotated.copy()
            overlay[y1:y2, x1:x2] = color
            annotated = cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"{name or 'unknown'} | {status} | {clamp_float(det.get('name_confidence')):.2f}"
            cv2.putText(annotated, label, (x1, max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
        rows.append(
            {
                "image": image_path.name,
                "instance_id": f"end2end_{run_id}_{idx:04d}",
                "count_included": bool(det.get("count_included", valid)) and valid,
                "name": name,
                "spec": spec,
                "status": status,
                "name_confidence": round(clamp_float(det.get("name_confidence", det.get("confidence", 0.0))), 4),
                "spec_confidence": round(clamp_float(det.get("spec_confidence", 0.0)), 4),
                "sam3_prompt": "qwen_end2end",
                "sam3_score": 0.0,
                "area_ratio": round(((x2 - x1) * (y2 - y1) / max(1, width * height)) if bbox else 0.0, 5),
                "bbox": [x1, y1, x2, y2],
                "crop_path": crop_path,
                "mask_path": mask_path,
                "needs_review": needs_review,
                "name_reason": str(det.get("reason", ""))[:500],
                "name_visible_evidence": str(det.get("visible_evidence", ""))[:500],
                "spec_reason": str(det.get("reason", ""))[:500],
                "spec_visible_evidence": str(det.get("visible_evidence", ""))[:500],
                "name_parse_error": name_parse_error,
                "spec_parse_error": spec_parse_error,
                "name_raw_text": raw_text,
                "spec_raw_text": raw_text,
            }
        )
    annotation = output_dir / "annotations" / f"end2end_{image_path.name}"
    write_image(annotation, annotated)
    return rows, annotation


def scale_detection_bboxes(detections: list[dict[str, Any]], sx: float, sy: float) -> list[dict[str, Any]]:
    scaled: list[dict[str, Any]] = []
    for det in detections:
        copied = dict(det)
        bbox = copied.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                copied["bbox"] = [
                    float(bbox[0]) * sx,
                    float(bbox[1]) * sy,
                    float(bbox[2]) * sx,
                    float(bbox[3]) * sy,
                ]
            except Exception:
                pass
        scaled.append(copied)
    return scaled


def normalize_end2end_bbox_coordinates(
    detections: list[dict[str, Any]], width: int, height: int
) -> tuple[list[dict[str, Any]], str]:
    numeric_boxes: list[list[float]] = []
    for detection in detections:
        bbox = detection.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                numeric_boxes.append([float(value) for value in bbox])
            except Exception:
                pass
    uses_normalized_1000 = bool(numeric_boxes) and all(
        0 <= value <= 1000 for bbox in numeric_boxes for value in bbox
    ) and any(bbox[2] > width or bbox[3] > height for bbox in numeric_boxes)
    if not uses_normalized_1000:
        return detections, "pixels"
    converted: list[dict[str, Any]] = []
    for detection in detections:
        copied = dict(detection)
        bbox = copied.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                copied["bbox"] = [
                    float(bbox[0]) * width / 1000.0,
                    float(bbox[1]) * height / 1000.0,
                    float(bbox[2]) * width / 1000.0,
                    float(bbox[3]) * height / 1000.0,
                ]
            except Exception:
                pass
        converted.append(copied)
    return converted, "normalized_1000"


def row_to_detection_json(row: dict[str, Any]) -> dict[str, Any]:
    version = int(time.time() * 1000)
    return {
        "instance_id": row["instance_id"],
        "image": row["image"],
        "prompt": "qwen_end2end",
        "sam3_score": row.get("name_confidence", 0.0),
        "area_ratio": row.get("area_ratio", 0.0),
        "bbox": row.get("bbox", []),
        "crop_path": row.get("crop_path", ""),
        "mask_path": row.get("mask_path", ""),
        "crop_url": artifact_url(row.get("crop_path", ""), version),
        "mask_url": artifact_url(row.get("mask_path", ""), version),
        "selected": bool(row.get("count_included", False)),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def api_get_config() -> dict[str, Any]:
    log_event("Config loaded.")
    return {"config": public_config(load_config())}


@app.get("/api/qwen/models")
def api_qwen_models() -> dict[str, Any]:
    root = repo_root() / "models" / "qwen"
    models: list[dict[str, str]] = []
    if root.exists():
        for path in sorted(root.iterdir()):
            if not path.is_dir():
                continue
            if not (path / "config.json").exists():
                continue
            models.append({"label": path.name, "path": portable_path(path)})
    return {"models": models}


@app.post("/api/config")
def api_save_config(payload: ConfigPayload) -> dict[str, Any]:
    if SESSION.sam_run_lock.locked():
        raise HTTPException(409, "任务运行中，请等待结束后再保存配置")
    config = save_config(payload.config)
    log_event(f"Config saved. qwen_backend={config.get('qwen_backend')}, output_dir={config.get('output_dir')}")
    load_catalog_from_config(config)
    return {"config": public_config(config)}


@app.post("/api/catalog/load")
async def api_catalog_load(
    catalog_path: str = Form(""),
    sheet_name: str = Form("Sheet1"),
    file: UploadFile | None = File(None),
) -> dict[str, Any]:
    try:
        if SESSION.sam_run_lock.locked():
            raise HTTPException(409, "任务运行中，请等待结束后再导入目录")
        if file and file.filename:
            path = write_upload(file, "catalogs")
        elif catalog_path.strip():
            path = project_path(catalog_path.strip())
        else:
            raise HTTPException(status_code=400, detail="Provide catalog file or catalog_path")
        catalog = build_text_catalog(path, sheet_name)
        SESSION.catalog = catalog
        SESSION.catalog_path = path
        SESSION.config = {**SESSION.config, "catalog_xlsx": portable_path(path), "sheet_name": sheet_name}
        save_text_catalog(catalog, current_output_dir() / "text_catalog.json")
        log_event(f"Catalog loaded: {path} items={len(catalog.items)} unique_names={len(catalog.names)}")
        return {"catalog_path": portable_path(path), "preview": catalog_preview(catalog), **catalog_to_json(catalog)}
    except HTTPException:
        raise
    except Exception as exc:
        SESSION.last_error = repr(exc)
        log_event(f"Catalog load failed: {exc!r}")
        raise HTTPException(status_code=500, detail=repr(exc)) from exc


@app.get("/api/catalog/current")
def api_catalog_current() -> dict[str, Any]:
    if SESSION.catalog is None:
        return {"loaded": False, "catalog_path": str(SESSION.catalog_path or ""), "preview": []}
    return {
        "loaded": True,
        "catalog_path": portable_path(SESSION.catalog_path) if SESSION.catalog_path else "",
        "preview": catalog_preview(SESSION.catalog),
        **catalog_to_json(SESSION.catalog),
    }


@app.get("/api/mock-inventory")
def api_mock_inventory(location: str) -> dict[str, Any]:
    """Local simulation only: the real backend contract is not yet connected."""
    if SESSION.catalog is None:
        raise HTTPException(400, "请先导入盘库目录")
    from backend_presence_test import mock_inventory_for_location
    try:
        if SESSION.catalog.source_path and SESSION.catalog.source_signature:
            stat = Path(SESSION.catalog.source_path).stat()
            if (stat.st_size, stat.st_mtime_ns) != tuple(SESSION.catalog.source_signature):
                raise ValueError("目录表格已变化，请重新导入目录。")
        inventory = mock_inventory_for_location(SESSION.catalog, location)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"source": "local_mock", "notice": "模拟后端清单，尚未连接真实库存系统。", **inventory}


@app.get("/api/catalog/photo/{cell}")
def api_catalog_photo(cell: str) -> StreamingResponse:
    catalog = SESSION.catalog
    if not catalog or cell not in catalog.image_map or not re.fullmatch(r"[A-Z]+[1-9][0-9]*", cell):
        raise HTTPException(status_code=404, detail="Catalog photo not found")
    member = catalog.image_map[cell]
    try:
        stat = Path(catalog.source_path).stat()
        if catalog.source_signature != (stat.st_size, stat.st_mtime_ns):
            raise HTTPException(status_code=409, detail="Workbook changed; reload catalog before viewing photos")
        with ZipFile(catalog.source_path) as archive:
            data = archive.read(member)
    except (OSError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Catalog photo is unavailable") from exc
    suffix = Path(member).suffix.lower()
    media_type = {".png": "image/png", ".jpeg": "image/jpeg", ".jpg": "image/jpeg"}.get(suffix)
    if not media_type:
        raise HTTPException(status_code=415, detail="Unsupported catalog image type")
    return StreamingResponse(io.BytesIO(data), media_type=media_type)


@app.post("/api/image/load")
async def api_image_load(
    image_path: str = Form(""),
    file: UploadFile | None = File(None),
    depth_path: str = Form(""),
    depth_file: UploadFile | None = File(None),
    use_depth_roi: str = Form("true"),
) -> dict[str, Any]:
    try:
        if SESSION.sam_run_lock.locked():
            raise HTTPException(409, "任务运行中，请等待结束后再加载图片")
        if file and getattr(file, "filename", None):
            path = write_upload(file, "images")
        elif isinstance(image_path, str) and image_path.strip():
            path = project_path(image_path.strip())
        else:
            raise HTTPException(status_code=400, detail="Provide image file or image_path")
        image = read_image(path)
        raw_depth_flag = use_depth_roi if isinstance(use_depth_roi, (str, bool)) else SESSION.config.get("use_depth_roi", True)
        if isinstance(raw_depth_flag, bool):
            depth_enabled = raw_depth_flag
        else:
            depth_enabled = str(raw_depth_flag).strip().lower() not in ("false", "0", "no", "off")
        explicit_depth: Path | None = None
        if depth_enabled:
            if depth_file and getattr(depth_file, "filename", None):
                explicit_depth = write_upload(depth_file, "depths")
            elif isinstance(depth_path, str) and depth_path.strip():
                explicit_depth = project_path(depth_path.strip())
            paired_depth = find_paired_depth_path(path, explicit_depth)
        else:
            paired_depth = None
        loc_norm, layer_num = infer_location_and_layer(path)
        SESSION.allowed_roots.add(path.parent.resolve())
        SESSION.image_path = path
        SESSION.depth_path = paired_depth
        SESSION.sam_image_signature = None
        SESSION.candidates = []
        SESSION.rows = []
        SESSION.config = {
            **SESSION.config,
            "image_path": portable_path(path),
            "depth_path": portable_path(explicit_depth) if explicit_depth else "",
            "use_depth_roi": depth_enabled,
        }
        log_event(
            f"Image loaded: {path} shape={image.shape[1]}x{image.shape[0]} "
            f"location={loc_norm or '-'} layer={layer_num or '-'} depth={paired_depth or '-'} "
            f"use_depth_roi={depth_enabled}"
        )
        return {
            "image_path": portable_path(path),
            "image_url": artifact_url(path),
            "depth_path": portable_path(paired_depth) if paired_depth else "",
            "depth_available": paired_depth is not None,
            "depth_explicit": explicit_depth is not None,
            "use_depth_roi": depth_enabled,
            "location": loc_norm,
            "layer": layer_num,
            "shape": {"height": int(image.shape[0]), "width": int(image.shape[1])},
        }
    except HTTPException:
        raise
    except Exception as exc:
        SESSION.last_error = repr(exc)
        log_event(f"Image load failed: {exc!r}")
        raise HTTPException(status_code=500, detail=repr(exc)) from exc


@app.post("/api/sam/run")
def api_sam_run(payload: SamRunPayload) -> dict[str, Any]:
    if SESSION.qwen_run_lock.locked():
        log_event("SAM blocked: Qwen run is already in progress.")
        raise HTTPException(status_code=409, detail="Qwen is already running. Wait for it to finish before starting SAM.")
    if not SESSION.sam_run_lock.acquire(blocking=False):
        log_event("SAM blocked: another SAM run is already in progress.")
        raise HTTPException(status_code=409, detail="SAM is already running. Wait for it to finish before starting again.")
    try:
        if SESSION.image_path is None:
            raise HTTPException(status_code=400, detail="Load an image first")
        sam_image = SESSION.image_path
        original_signature = image_signature(sam_image)
        SESSION.sam_image_signature = None
        SESSION.candidates = []
        SESSION.rows = []
        output_dir = current_output_dir(payload.config)
        for name in ("annotations", "crops", "masks"):
            (output_dir / name).mkdir(parents=True, exist_ok=True)
        args = args_from_config(payload.config or {}, output_dir)
        args.log_callback = log_event
        SESSION.status = "running_sam"
        release_cached_models()
        log_event(
            f"SAM started: image={SESSION.image_path}, prompts={args.sam3_prompts}, "
            f"threshold={args.sam3_threshold}, long_side={args.sam3_long_side}, use_depth_roi={args.use_depth_roi}"
        )
        start = time.time()
        candidates, stats = collect_sam3_candidates(args, [sam_image])
        log_event(f"SAM raw candidates={stats.get('raw_sam3_candidates')} kept={stats.get('sam3_candidates')}")
        write_candidate_assets(candidates, output_dir)
        log_event(f"SAM assets written: crops/masks in {output_dir}")
        if SESSION.image_path != sam_image or image_signature(sam_image) != original_signature:
            raise HTTPException(409, "图片在分割期间发生变化，请重新加载并分割")
        roi_map = getattr(args, "depth_roi_map", {}) or {}
        roi_result = roi_map.get(str(sam_image.resolve()))
        overlay = draw_sam_overlay(sam_image, candidates, output_dir, roi_result=roi_result)
        SESSION.candidates = candidates
        SESSION.sam_image_signature = original_signature
        SESSION.rows = []
        SESSION.output_dir = output_dir
        SESSION.status = "idle"
        log_event(f"SAM finished in {round(time.time() - start, 2)}s overlay={overlay}")
        return {
            "seconds": round(time.time() - start, 2),
            "overlay_url": artifact_url(overlay, int(time.time() * 1000)),
            "candidates": [candidate_to_json(c) for c in candidates],
            **stats,
        }
    except HTTPException:
        SESSION.status = "idle"
        raise
    except Exception as exc:
        SESSION.status = "idle"
        SESSION.last_error = repr(exc)
        log_event(f"SAM failed: {exc!r}")
        raise HTTPException(status_code=500, detail=repr(exc)) from exc
    finally:
        SESSION.sam_run_lock.release()


def release_cached_models():
    SESSION.qwen_classifier = None
    SESSION.qwen_cache_key = None
    SESSION.sam3_adapter = None
    SESSION.sam3_cache_key = None
    SESSION.qwen_preload_status = "not_loaded"
    SESSION.sam3_preload_status = "not_loaded"
    clear_cuda()


@app.get('/api/photo-change/presets')
def photo_change_presets():
    from photo_change import depth_only_presets, presets
    return {'locations': presets(), 'depth_locations': depth_only_presets()}


def photo_change_public(result):
    from photo_change import RECORDS
    folder = RECORDS / result['id']
    urls = {name: artifact_url(folder / filename) for name, filename in result.get('files', {}).items()
            if name in ('before', 'after', 'aligned', 'annotation', 'correspond_before', 'correspond_after', 'depth_roi_mask')}
    if 'aligned' not in urls and (folder / 'aligned.png').is_file():
        urls['aligned'] = artifact_url(folder / 'aligned.png')
    output={**result, 'urls': urls}
    if isinstance(result.get('candidates'),dict):
        output['candidates']={}
        for side in ('before','after'):
            output['candidates'][side]=[]
            for item in result['candidates'].get(side,[]):
                safe=dict(item)
                for field in ('crop','mask'):
                    filename=item.get(field,'')
                    if re.fullmatch(r'(?:before|after)_\d{4}_(?:crop|mask)\.png',filename) and (folder/filename).is_file():
                        safe[field+'_url']=artifact_url(folder/filename)
                output['candidates'][side].append(safe)
    return output


@app.get('/api/photo-change/history')
def photo_change_history(location: str):
    from photo_change import RECORDS, all_presets_with_depth
    if location not in all_presets_with_depth(): raise HTTPException(400, '库位没有预设')
    found = []
    if RECORDS.exists():
        for path in sorted(RECORDS.glob('*/result.json'), reverse=True):
            try:
                result = json.loads(path.read_text(encoding='utf-8'))
                if result.get('location') == location and result.get('id') == path.parent.name:
                    found.append(photo_change_public(result))
            except (OSError, ValueError):
                continue
    return {'records': found}


@app.get('/api/photo-change/history/{record_id}')
def photo_change_record(record_id: str):
    from photo_change import RECORDS
    if not re.fullmatch(r'\d{8}_\d{6}_[0-9a-f]{12}', record_id): raise HTTPException(404, '记录不存在')
    path = RECORDS / record_id / 'result.json'
    if not path.is_file(): raise HTTPException(404, '记录不存在')
    result = json.loads(path.read_text(encoding='utf-8'))
    if result.get('id') != record_id: raise HTTPException(400, '记录无效')
    return photo_change_public(result)


@app.post("/api/batch/scan")
def api_batch_scan(payload: BatchScanPayload) -> dict[str, Any]:
    raw_dir = str(payload.batch_dir or "").strip()
    if not raw_dir:
        raise HTTPException(status_code=400, detail="请提供批次目录路径")
    dir_path = project_path(raw_dir)
    if not dir_path.is_dir():
        raise HTTPException(status_code=400, detail=f"目录不存在：{dir_path}")
    resolved_dir = dir_path.resolve()
    SESSION.allowed_roots.add(resolved_dir)
    SESSION.config = {**SESSION.config, "batch_dir": raw_dir}
    items = scan_batch_directory(dir_path)
    return {
        "batch_dir": raw_dir,
        "resolved_dir": str(resolved_dir),
        "count": len(items),
        "depth_count": sum(1 for x in items if x["has_depth"]),
        "locations": [
            {
                "location": x["location"],
                "layer": x["layer"],
                "rgb_path": portable_path(x["rgb_path"]),
                "depth_path": portable_path(x["depth_path"]) if x["depth_path"] else "",
                "has_depth": x["has_depth"],
            }
            for x in items
        ],
    }


@app.post("/api/photo-change/resolve-dirs")
def api_photo_change_resolve_dirs(payload: PhotoChangeResolvePayload) -> dict[str, Any]:
    from photo_change import all_presets_with_depth
    location = str(payload.location or "").strip()
    if location not in all_presets_with_depth():
        raise HTTPException(status_code=400, detail=f"库位没有预设：{location}")

    def _resolve_side(raw_dir: str) -> dict[str, Any]:
        text = str(raw_dir or "").strip()
        if not text:
            return {"found": False, "error": "未填写目录路径"}
        d = project_path(text)
        if not d.is_dir():
            return {"found": False, "error": f"目录不存在：{d}"}
        SESSION.allowed_roots.add(d.resolve())
        rgb_p, dep_p = resolve_location_in_directory(d, location)
        if rgb_p is None:
            return {"found": False, "error": f"目录中未找到库位 {location} 的图片"}
        SESSION.allowed_roots.add(rgb_p.parent.resolve())
        dep_active = bool(payload.use_depth_roi and dep_p is not None)
        return {
            "found": True,
            "rgb_path": portable_path(rgb_p),
            "rgb_name": rgb_p.name,
            "image_url": artifact_url(rgb_p, int(time.time() * 1000)),
            "depth_path": portable_path(dep_p) if dep_active else "",
            "depth_name": dep_p.name if dep_active else "",
            "has_depth": dep_active,
        }

    return {
        "location": location,
        "before": _resolve_side(payload.before_dir),
        "after": _resolve_side(payload.after_dir),
    }


@app.post('/api/photo-change/compare')
def photo_change_compare(location: str = Form(...), confirmed: bool = Form(False),
                         before_file: UploadFile | None = File(None), after_file: UploadFile | None = File(None),
                         before_path: str = Form(""), after_path: str = Form(""),
                         before_depth_file: UploadFile | None = File(None),
                         after_depth_file: UploadFile | None = File(None),
                         before_depth_path: str = Form(""), after_depth_path: str = Form(""),
                         parameters: str = Form(...), config: str = Form('{}')):
    from photo_change import run
    if not confirmed: raise HTTPException(400, '请确认同一库位、固定机位及预览框')
    if not SESSION.sam_run_lock.acquire(blocking=False): raise HTTPException(409, '其他模型任务正在运行')
    try:
        params = json.loads(parameters)
        args = args_from_config(json.loads(config), DEFAULT_OUTPUT_DIR)
        args.log_callback = log_event
        release_cached_models()
        SESSION.status = 'running_photo_change'
        max_bytes = 30 * 1024 * 1024 + 1

        def _read_rgb_bytes(up: UploadFile | None, path_str: str, label: str) -> tuple[bytes, Path | None]:
            if up is not None and getattr(up, 'filename', None):
                return up.file.read(max_bytes), None
            if isinstance(path_str, str) and path_str.strip():
                p = project_path(path_str.strip())
                if not p.is_file():
                    raise HTTPException(400, f'{label}图片不存在：{p}')
                return p.read_bytes(), p
            raise HTTPException(400, f'请提供{label}图片')

        def _read_depth_bytes(up: UploadFile | None, dep_str: str, rgb_p: Path | None) -> bytes | None:
            if not bool(params.get('use_depth_roi', True)):
                return None
            if up is not None and getattr(up, 'filename', None):
                return up.file.read(max_bytes)
            if isinstance(dep_str, str) and dep_str.strip():
                dp = project_path(dep_str.strip())
                if dp.is_file():
                    return dp.read_bytes()
            if rgb_p is not None:
                paired = find_paired_depth_path(rgb_p)
                if paired is not None and paired.is_file():
                    return paired.read_bytes()
            return None

        before_bytes, before_rgb_path = _read_rgb_bytes(before_file, before_path, '上次盘库')
        after_bytes, after_rgb_path = _read_rgb_bytes(after_file, after_path, '最新采集')
        before_dep_bytes = _read_depth_bytes(before_depth_file, before_depth_path, before_rgb_path)
        after_dep_bytes = _read_depth_bytes(after_depth_file, after_depth_path, after_rgb_path)
        result = run(
            location,
            before_bytes,
            after_bytes,
            params,
            args,
            log_event,
            before_depth_data=before_dep_bytes,
            after_depth_data=after_dep_bytes,
        )
        return photo_change_public(result)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        clear_cuda()
        SESSION.status = 'idle'
        SESSION.sam_run_lock.release()


@app.post("/api/classify")
def api_classify(payload: QwenPayload) -> dict[str, Any]:
    return classify_request(payload, legacy=False)


@app.post("/api/mock-inventory/match")
def api_match_mock_inventory(payload: InventoryPresencePayload) -> dict[str, Any]:
    """Compare every SAM crop with each supplied name, without calling a backend."""
    if not SESSION.sam_run_lock.acquire(blocking=False):
        raise HTTPException(409, "其他模型任务正在运行，请稍后重试")
    engine = None
    try:
        from backend_presence_test import backend_items, match_each_item, verify_image_location
        if SESSION.catalog is None or SESSION.image_path is None:
            raise HTTPException(400, "请先导入目录并加载图片")
        location = payload.inventory.get("location")
        if not isinstance(location, str) or not location.strip():
            raise HTTPException(400, "模拟清单必须包含非空 location")
        location = location.strip()
        if not math.isfinite(payload.threshold) or not -1 <= payload.threshold <= 1:
            raise HTTPException(400, "余弦相似度阈值须在 -1 到 1 之间")
        try:
            items = backend_items(payload.inventory)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not items:
            raise HTTPException(400, "模拟清单为空，请至少提供一个物资名称")
        if not SESSION.candidates or SESSION.sam_image_signature is None:
            raise HTTPException(400, "请先对当前图片运行 SAM 分割")
        try:
            if image_signature(SESSION.image_path) != SESSION.sam_image_signature:
                raise ValueError("当前图片已变化，请重新加载并运行 SAM 分割")
            if any(c.image_path.resolve() != SESSION.image_path.resolve() for c in SESSION.candidates):
                raise ValueError("分割候选不属于当前图片，请重新运行 SAM")
            provenance = verify_image_location(SESSION.catalog, SESSION.image_path, location)
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(400, str(exc)) from exc
        candidates = list(SESSION.candidates)
        valid = [c for c in candidates if not c.asset_error and c.crop_path and c.crop_path.is_file()]
        excluded = len(candidates) - len(valid)
        if not valid:
            raise HTTPException(400, "没有有效白底候选，请检查 SAM 分割结果")
        args = args_from_config(payload.config or {}, current_output_dir(payload.config))
        release_cached_models()
        SESSION.status = "running_inventory_presence"
        start = time.time()
        from mobileclip_classifier import MobileCLIPClassifier
        engine = MobileCLIPClassifier(args.mobileclip_model_dir, args.device, log_event)
        rows = match_each_item(engine, [(c.instance_id, c.crop_path) for c in valid], items, payload.threshold)
        by_id = {c.instance_id: (index + 1, c) for index, c in enumerate(candidates)}
        for row in rows:
            evidence = by_id.get(row["best_candidate_id"])
            row["evidence_candidate_number"] = evidence[0] if evidence else None
            row["evidence_crop_url"] = artifact_url(evidence[1].crop_path) if evidence else None
        seconds = round(time.time() - start, 2)
        log_event(f"模拟清单匹配完成: location={location}, items={len(rows)}, crops={len(valid)}, seconds={seconds}")
        return {"source": "simulated_backend", "location": location, "threshold": payload.threshold,
                "score_type": "uncalibrated_image_text_cosine", "provenance": provenance,
                "candidate_count": len(valid), "excluded_candidates": excluded,
                "items": rows, "seconds": seconds}
    except HTTPException:
        raise
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        SESSION.last_error = repr(exc)
        log_event(f"模拟清单匹配失败: {exc!r}")
        raise HTTPException(500, f"清单匹配失败: {exc!r}") from exc
    finally:
        if engine is not None:
            del engine
        clear_cuda()
        SESSION.status = "idle"
        SESSION.sam_run_lock.release()


@app.post("/api/mobileclip/prototypes")
def api_mobileclip_prototypes(payload: ConfigPayload):
    if SESSION.sam_run_lock.locked() or not SESSION.qwen_run_lock.acquire(blocking=False):
        raise HTTPException(409, "A model is already running")
    engine = None
    try:
        release_cached_models()
        from mobileclip_classifier import MobileCLIPClassifier
        args = args_from_config(payload.config, current_output_dir(payload.config))
        engine = MobileCLIPClassifier(args.mobileclip_model_dir, args.device, log_event)
        if args.label_sheet_xlsx and Path(args.label_sheet_xlsx).is_file():
            return engine.prepare_from_label_sheet(
                args.label_sheet_xlsx, args.label_crops_dir, args.mobileclip_cache_dir
            )
        if SESSION.catalog is None:
            raise HTTPException(400, "Load a catalog or configure label_sheet_xlsx first")
        return engine.prepare(SESSION.catalog, args.mobileclip_cache_dir)
    finally:
        del engine
        clear_cuda()
        SESSION.qwen_run_lock.release()


@app.post("/api/qwen/classify")
def api_qwen_classify(payload: QwenPayload) -> dict[str, Any]:
    return classify_request(payload, legacy=True)


def classify_request(payload: QwenPayload, legacy: bool) -> dict[str, Any]:
    if SESSION.sam_run_lock.locked():
        log_event("Qwen blocked: SAM run is already in progress.")
        raise HTTPException(status_code=409, detail="SAM is already running. Wait for it to finish before classification.")
    if not SESSION.qwen_run_lock.acquire(blocking=False):
        log_event("Qwen blocked: another classification run is already in progress.")
        raise HTTPException(status_code=409, detail="Qwen classification is already running. Wait for it to finish before starting again.")
    try:
        log_event(f"Qwen classify request received: selected_ids={len(payload.selected_ids)}")
        output_dir = current_output_dir(payload.config)
        args = args_from_config(payload.config or {}, output_dir)
        args.log_callback = log_event
        if legacy:
            args.classifier_type = "qwen"
        if args.classifier_type not in {"qwen", "mobileclip2"}:
            raise HTTPException(400, "Unknown classifier type")
        use_label_sheet = (
            args.classifier_type == "mobileclip2"
            and args.label_sheet_xlsx is not None
            and Path(args.label_sheet_xlsx).is_file()
        )
        if SESSION.catalog is None and not use_label_sheet:
            log_event("Qwen blocked: catalog is not loaded.")
            raise HTTPException(status_code=400, detail="Load an Excel catalog first")
        if not SESSION.candidates:
            log_event("Qwen blocked: SAM candidates are empty. Run SAM first.")
            raise HTTPException(status_code=400, detail="Run SAM first")
        selected = set(payload.selected_ids)
        candidates = [c for c in SESSION.candidates if c.instance_id in selected]
        if not candidates:
            log_event("Qwen blocked: no selected candidates matched current SAM candidates.")
            raise HTTPException(status_code=400, detail="Select at least one candidate")
        release_cached_models()
        SESSION.status = "running_qwen"
        model_label = str(args.mobileclip_model_dir) if args.classifier_type == "mobileclip2" else (args.siliconflow_model if args.qwen_backend == "siliconflow" else str(args.qwen_model_dir))
        log_event(
            f"Classification started: classifier={args.classifier_type}, model={model_label}, "
            f"selected={len(candidates)}, label_sheet={args.label_sheet_xlsx if use_label_sheet else '-'}"
        )
        start = time.time()
        classify_candidates(args, SESSION.catalog, candidates)
        log_event("Classification raw pass complete. Starting duplicate merge.")
        included_ids = post_dedupe_valid(candidates)
        log_event(f"Duplicate merge complete: counted={len(included_ids)}, total_rows={len(candidates)}")
        rows = [row_from_candidate(c, included_ids) for c in candidates]
        if SESSION.catalog is not None:
            attach_catalog_candidates(rows, SESSION.catalog)
        from mobileclip_classifier import summarize_category_counts
        counted_rows = [r for r in rows if r.get("count_included")]
        category_counts = summarize_category_counts(
            counted_rows, name_key="name", low_conf_key="low_confidence", score_key="name_confidence"
        )
        label_sheet_audit = next(
            ((c.qwen_decision or {}).get("label_sheet_audit") for c in candidates if (c.qwen_decision or {}).get("label_sheet_audit")),
            None,
        )
        for row in rows:
            log_event(
                f"Classify row: candidate={row.get('instance_id')}, count={row.get('count_included')}, "
                f"name={row.get('name') or '-'}, score={row.get('name_confidence')}, status={row.get('status') or '-'}"
            )
        SESSION.rows = rows
        SESSION.status = "idle"
        log_event(f"Classification finished in {round(time.time() - start, 2)}s rows={len(rows)}")
        catalog_names = list(SESSION.catalog.names) if SESSION.catalog is not None else []
        extra_names = sorted({r.get("name", "") for r in rows if r.get("name")} - set(catalog_names))
        specs_by_name = catalog_to_json(SESSION.catalog)["specs_by_name"] if SESSION.catalog is not None else {}
        return {
            "seconds": round(time.time() - start, 2),
            "rows": rows,
            "category_counts": category_counts,
            "label_sheet_audit": label_sheet_audit,
            "names": catalog_names + extra_names,
            "specs_by_name": specs_by_name,
        }
    except HTTPException:
        SESSION.status = "idle"
        raise
    except Exception as exc:
        SESSION.status = "idle"
        SESSION.last_error = repr(exc)
        log_event(f"Qwen failed: {exc!r}")
        raise HTTPException(status_code=500, detail=repr(exc)) from exc
    finally:
        SESSION.qwen_run_lock.release()


@app.post("/api/qwen/end_to_end")
def api_qwen_end_to_end(payload: EndToEndPayload) -> dict[str, Any]:
    if SESSION.sam_run_lock.locked():
        log_event("Qwen end-to-end blocked: SAM run is already in progress.")
        raise HTTPException(status_code=409, detail="SAM is already running. Wait for it to finish before end-to-end recognition.")
    if not SESSION.qwen_run_lock.acquire(blocking=False):
        log_event("Qwen end-to-end blocked: another Qwen run is already in progress.")
        raise HTTPException(status_code=409, detail="Qwen is already running. Wait for it to finish before starting again.")
    classifier: QwenTextClassifier | None = None
    try:
        log_event("Qwen end-to-end request received.")
        if SESSION.catalog is None:
            log_event("Qwen end-to-end blocked: catalog is not loaded.")
            raise HTTPException(status_code=400, detail="Load an Excel catalog first")
        if SESSION.image_path is None:
            log_event("Qwen end-to-end blocked: image is not loaded.")
            raise HTTPException(status_code=400, detail="Load an image first")
        output_dir = current_output_dir(payload.config)
        for name in ("annotations", "crops", "masks"):
            (output_dir / name).mkdir(parents=True, exist_ok=True)
        args = args_from_config(payload.config or {}, output_dir)
        image = read_image(SESSION.image_path)
        height, width = image.shape[:2]
        infer_image, sx, sy = resize_long_side(image, args.qwen_end2end_long_side)
        infer_h, infer_w = infer_image.shape[:2]
        infer_path = output_dir / "cache" / f"end2end_input_{int(time.time() * 1000)}.jpg"
        write_image(infer_path, infer_image)
        SESSION.status = "running_qwen_end2end"
        SESSION.candidates = []
        SESSION.sam_image_signature = None
        SESSION.rows = []
        release_cached_models()
        model_label = args.siliconflow_model if args.qwen_backend == "siliconflow" else str(args.qwen_model_dir)
        log_event(
            f"Qwen end-to-end started: backend={args.qwen_backend}, model={model_label}, "
            f"image={SESSION.image_path}, original={width}x{height}, infer={infer_w}x{infer_h}, "
            f"scale=({sx:.3f},{sy:.3f}), thinking={args.qwen_enable_thinking}"
        )
        start = time.time()
        classifier = QwenTextClassifier(
            args.qwen_model_dir,
            args.device,
            args.qwen_name_max_new_tokens,
            args.qwen_spec_max_new_tokens,
            args.qwen_backend,
            log_event,
            args.qwen_enable_thinking,
        )
        coarse_prompt = build_end2end_shortlist_prompt(SESSION.catalog, infer_w, infer_h)
        coarse_tokens = min(512, int(args.qwen_end2end_max_new_tokens))
        log_event(
            f"Qwen end-to-end shortlist prompt ready: chars={len(coarse_prompt)}, max_tokens={coarse_tokens}"
        )
        raw_coarse = classifier.generate(infer_path, coarse_prompt, coarse_tokens)
        log_event(
            "Qwen end-to-end shortlist raw: "
            + re.sub(r"\s+", " ", raw_coarse).strip()[:1200]
        )
        parsed_coarse = parse_json_object(raw_coarse)
        shortlist, coarse_valid, coarse_error = constrain_shortlist(
            parsed_coarse, SESSION.catalog, raw_coarse, limit=12
        )
        coarse_detections: list[dict[str, Any]] = []
        if not shortlist:
            shortlist = [name for name in SESSION.catalog.names if name and name in raw_coarse][:12]
        log_event(
            f"Qwen end-to-end shortlist parsed: valid={coarse_valid}, "
            f"names={shortlist}, parse_error={coarse_error or '-'}"
        )

        if shortlist:
            prompt = build_end2end_prompt(SESSION.catalog, infer_w, infer_h, shortlist, coarse_detections)
            loaded_variants = sum(len(SESSION.catalog.by_name.get(name, [])) for name in shortlist)
            log_event(
                f"Qwen end-to-end detail prompt ready: chars={len(prompt)}, "
                f"shortlist={len(shortlist)}, loaded_variants={loaded_variants}, "
                f"max_tokens={args.qwen_end2end_max_new_tokens}"
            )
            raw_text = classifier.generate(infer_path, prompt, args.qwen_end2end_max_new_tokens)
            log_event(
                "Qwen end-to-end detail raw: "
                + re.sub(r"\s+", " ", raw_text).strip()[:1600]
            )
            detections, parse_error = parse_json_payload(raw_text)
        else:
            raw_text = raw_coarse
            detections = []
            parse_error = coarse_error or "no_end2end_shortlist"
        log_event(
            f"Qwen end-to-end detail parsed: detections={len(detections)}, parse_error={parse_error or '-'}"
        )
        detections, bbox_mode = normalize_end2end_bbox_coordinates(detections, infer_w, infer_h)
        log_event(f"Qwen end-to-end bbox coordinate mode: {bbox_mode}")
        detections = scale_detection_bboxes(detections, sx, sy)
        rows, annotation = normalize_end2end_rows(detections, raw_text, SESSION.catalog, SESSION.image_path, output_dir)
        attach_catalog_candidates(rows, SESSION.catalog)
        if parse_error and not rows:
            rows = [
                {
                    "image": SESSION.image_path.name,
                    "instance_id": f"end2end_parse_failed_{int(time.time() * 1000)}",
                    "count_included": False,
                    "name": "",
                    "spec": "",
                    "status": "invalid_candidate",
                    "name_confidence": 0.0,
                    "spec_confidence": 0.0,
                    "sam3_prompt": "qwen_end2end",
                    "sam3_score": 0.0,
                    "area_ratio": 0.0,
                    "bbox": [0, 0, 0, 0],
                    "crop_path": "",
                    "mask_path": "",
                    "needs_review": True,
                    "name_reason": parse_error,
                    "name_visible_evidence": "",
                    "spec_reason": parse_error,
                    "spec_visible_evidence": "",
                    "name_parse_error": parse_error,
                    "spec_parse_error": parse_error,
                    "name_raw_text": raw_text,
                    "spec_raw_text": raw_text,
                }
            ]
            annotation = draw_sam_overlay(SESSION.image_path, [], output_dir)
        write_jsonl(output_dir / "text_prompt_detections.jsonl", rows)
        write_workbook(output_dir / "text_prompt_count.xlsx", rows, SESSION.catalog)
        SESSION.rows = rows
        SESSION.output_dir = output_dir
        SESSION.status = "idle"
        seconds = round(time.time() - start, 2)
        log_event(
            f"Qwen end-to-end finished in {seconds}s: rows={len(rows)}, "
            f"counted={sum(1 for row in rows if row.get('count_included'))}, annotation={annotation}"
        )
        return {
            "seconds": seconds,
            "rows": rows,
            "detections": [row_to_detection_json(row) for row in rows],
            "annotation_url": artifact_url(annotation, int(time.time() * 1000)),
            "raw_count": len(detections),
            "validated_count": len(rows),
            "parse_error": parse_error,
            "names": SESSION.catalog.names,
            "specs_by_name": catalog_to_json(SESSION.catalog)["specs_by_name"],
        }
    except HTTPException:
        SESSION.status = "idle"
        raise
    except Exception as exc:
        SESSION.status = "idle"
        SESSION.last_error = repr(exc)
        log_event(f"Qwen end-to-end failed: {exc!r}")
        raise HTTPException(status_code=500, detail=repr(exc)) from exc
    finally:
        if classifier is not None:
            del classifier
        clear_cuda()
        SESSION.qwen_run_lock.release()


@app.post("/api/results/save")
def api_results_save(payload: SavePayload) -> dict[str, Any]:
    try:
        if SESSION.catalog is None:
            raise HTTPException(status_code=400, detail="Load an Excel catalog first")
        if SESSION.image_path is None:
            raise HTTPException(status_code=400, detail="Load an image first")
        output_dir = current_output_dir(payload.config)
        rows = payload.rows or SESSION.rows
        if not rows:
            raise HTTPException(status_code=400, detail="No rows to save")
        attach_catalog_candidates(rows, SESSION.catalog, force_review=False)
        write_jsonl(output_dir / "text_prompt_detections.jsonl", rows)
        write_workbook(output_dir / "text_prompt_count.xlsx", rows, SESSION.catalog)
        annotate_images([SESSION.image_path], rows, output_dir)
        log_event(f"Results saved: rows={len(rows)} output_dir={output_dir}")
        manifest = {
            "status": "complete",
            "mode": "webui_sam3_crop_qwen35_text_prompt_only",
            "images": 1,
            "catalog_items": len(SESSION.catalog.items),
            "unique_names": len(SESSION.catalog.names),
            "detections": len(rows),
            "counted_instances": sum(1 for row in rows if row.get("count_included")),
            "review_required": sum(1 for row in rows if row.get("count_included") and row.get("status") != "auto_spec"),
            "invalid_candidates": sum(1 for row in rows if row.get("status") == "invalid_candidate"),
            "uses_siglip": False,
            "uses_reference_images": any(row.get("prototype_source") == "image+text" for row in rows),
            "classifier_types": sorted({row.get("classifier_type", "qwen") for row in rows}),
            "qwen_backend": ({**SESSION.config, **(payload.config or {})}).get("qwen_backend", "transformers"),
            "gpu": gpu_stats(),
        }
        (output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        SESSION.rows = rows
        return {
            "output_dir": portable_path(output_dir),
            "jsonl": portable_path(output_dir / "text_prompt_detections.jsonl"),
            "xlsx": portable_path(output_dir / "text_prompt_count.xlsx"),
            "annotation_url": artifact_url(output_dir / "annotations" / SESSION.image_path.name),
            "manifest": manifest,
        }
    except HTTPException:
        raise
    except Exception as exc:
        SESSION.last_error = repr(exc)
        raise HTTPException(status_code=500, detail=repr(exc)) from exc


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    return {
        "status": SESSION.status,
        "last_error": SESSION.last_error,
        "qwen_preload_status": SESSION.qwen_preload_status,
        "qwen_cache_key": SESSION.qwen_cache_key,
        "sam3_preload_status": SESSION.sam3_preload_status,
        "sam3_cache_key": SESSION.sam3_cache_key,
        "sam_running": SESSION.status == "running_sam",
        "qwen_running": SESSION.qwen_run_lock.locked() and SESSION.status != "running_sam",
        "gpu": gpu_stats(),
    }


@app.get("/api/logs")
def api_logs() -> dict[str, Any]:
    return {
        "lines": list(SESSION.logs),
        "status": SESSION.status,
        "last_error": SESSION.last_error,
        "qwen_preload_status": SESSION.qwen_preload_status,
        "sam3_preload_status": SESSION.sam3_preload_status,
        "sam_running": SESSION.sam_run_lock.locked(),
        "qwen_running": SESSION.qwen_run_lock.locked(),
    }


@app.post("/api/qwen/preload")
def api_qwen_preload(payload: ConfigPayload) -> dict[str, Any]:
    config = {**SESSION.config, **payload.config}
    start_qwen_preload(config, force=True)
    return {"qwen_preload_status": SESSION.qwen_preload_status}


@app.post("/api/logs/clear")
def api_logs_clear() -> dict[str, Any]:
    SESSION.logs.clear()
    log_event("Log cleared.")
    return {"lines": list(SESSION.logs)}


@app.post("/api/session/clear")
def api_session_clear() -> dict[str, Any]:
    if SESSION.sam_run_lock.locked():
        raise HTTPException(409, "任务运行中，请等待结束后再清空")
    SESSION.image_path = None
    SESSION.depth_path = None
    SESSION.sam_image_signature = None
    SESSION.candidates = []
    SESSION.rows = []
    SESSION.last_error = ""
    SESSION.status = "idle"
    log_event("Workspace cleared: image, SAM candidates, and classification rows reset.")
    return {"status": SESSION.status}


@app.get("/api/artifact")
def api_artifact(path: str) -> FileResponse:
    return FileResponse(ensure_artifact_path(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventory reasoning local WebUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=7860, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    uvicorn.run(app, host=cli.host, port=cli.port, ws="none")
