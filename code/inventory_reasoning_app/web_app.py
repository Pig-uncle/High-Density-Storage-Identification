from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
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


configure_runtime_env()

STATIC_DIR = APP_DIR / "web" / "static"
CONFIG_PATH = APP_DIR / "webui_config.json"
UPLOAD_DIR = repo_root() / "outputs" / "webui_uploads"
DEFAULT_OUTPUT_DIR = repo_root() / "outputs" / "webui_runs"


DEFAULT_CONFIG: dict[str, Any] = {
    "catalog_xlsx": str(repo_root() / "data" / "inventory_dataset" / "catalogs" / "密集库物资种类管理(2)_Qwen视觉描述.xlsx"),
    "image_path": str(repo_root() / "test" / "1.jpeg"),
    "output_dir": str(DEFAULT_OUTPUT_DIR),
    "sheet_name": "Sheet1",
    "sam3_model_dir": str(repo_root() / "models" / "sam3" / "facebook_sam3"),
    "sam3_prompts": "tool,industrial tool,hardware,hammer,wrench,hex key,allen wrench,L shaped hex key,metal tool,shackle,sling,connector,gauge,screw,cleaner",
    "sam3_threshold": 0.15,
    "sam3_mask_threshold": 0.5,
    "sam3_long_side": 1600,
    "min_area_ratio": 0.005,
    "max_area_ratio": 0.85,
    "dedupe_iou": 0.80,
    "dedupe_containment": 0.98,
    "qwen_model_dir": str(repo_root() / "models" / "qwen" / "Qwen3.5-4B"),
    "qwen_backend": "transformers",
    "classifier_type": "qwen",
    "mobileclip_model_dir": str(repo_root() / "models/mobileclip2/MobileCLIP2-S4"),
    "mobileclip_cache_dir": str(repo_root() / ".cache/mobileclip2"),
    "mobileclip_alpha": 0.5,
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
    "preload_qwen_on_startup": False,
    "preload_sam_on_startup": False,
}


class SessionState:
    def __init__(self) -> None:
        self.config: dict[str, Any] = dict(DEFAULT_CONFIG)
        self.catalog: TextCatalog | None = None
        self.catalog_path: Path | None = None
        self.image_path: Path | None = None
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


class SavePayload(BaseModel):
    rows: list[dict[str, Any]]
    config: dict[str, Any] | None = None


def load_config() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            return {**DEFAULT_CONFIG, **saved}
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
    path = Path(path_value)
    sheet_name = str(config.get("sheet_name") or "Sheet1")
    try:
        catalog = build_text_catalog(path, sheet_name)
    except Exception as exc:
        SESSION.last_error = repr(exc)
        log_event(f"Default catalog load failed: {exc!r}")
        return None
    SESSION.catalog = catalog
    SESSION.catalog_path = path
    SESSION.config = {**SESSION.config, "catalog_xlsx": str(path), "sheet_name": sheet_name}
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
    url = f"/api/artifact?path={quote(str(path))}"
    if version is not None:
        url += f"&v={quote(str(version))}"
    return url


def ensure_artifact_path(path_value: str) -> Path:
    path = Path(path_value).resolve()
    roots = [repo_root().resolve(), UPLOAD_DIR.resolve()]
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
    return SimpleNamespace(
        classifier_type=str(merged.get("classifier_type", "qwen")),
        mobileclip_model_dir=Path(merged.get("mobileclip_model_dir", DEFAULT_CONFIG["mobileclip_model_dir"])),
        mobileclip_cache_dir=Path(merged.get("mobileclip_cache_dir", DEFAULT_CONFIG["mobileclip_cache_dir"])),
        mobileclip_alpha=alpha,
        sam3_model_dir=Path(merged["sam3_model_dir"]),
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
        qwen_model_dir=Path(merged["qwen_model_dir"]),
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
    out = Path(merged.get("output_dir") or DEFAULT_OUTPUT_DIR)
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
        "crop_path": str(cand.crop_path or ""),
        "mask_path": str(cand.mask_path or ""),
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


def catalog_preview(catalog: TextCatalog, limit: int = 30) -> list[dict[str, Any]]:
    return [
        {
            "row": item.row,
            "name": item.name,
            "spec": item.spec,
            "item_type": item.item_type,
        }
        for item in catalog.items[:limit]
    ]


def draw_sam_overlay(image_path: Path, candidates: list[Candidate], output_dir: Path) -> Path:
    image = read_image(image_path)
    canvas = image.copy()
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
            mask_path = str(mask_file)
            crop_path = str(crop_file)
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
            models.append({"label": path.name, "path": str(path)})
    return {"models": models}


@app.post("/api/config")
def api_save_config(payload: ConfigPayload) -> dict[str, Any]:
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
        if file and file.filename:
            path = write_upload(file, "catalogs")
        elif catalog_path.strip():
            path = Path(catalog_path.strip())
        else:
            raise HTTPException(status_code=400, detail="Provide catalog file or catalog_path")
        catalog = build_text_catalog(path, sheet_name)
        SESSION.catalog = catalog
        SESSION.catalog_path = path
        SESSION.config = {**SESSION.config, "catalog_xlsx": str(path), "sheet_name": sheet_name}
        save_text_catalog(catalog, current_output_dir() / "text_catalog.json")
        log_event(f"Catalog loaded: {path} items={len(catalog.items)} unique_names={len(catalog.names)}")
        return {"catalog_path": str(path), "preview": catalog_preview(catalog), **catalog_to_json(catalog)}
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
        "catalog_path": str(SESSION.catalog_path or ""),
        "preview": catalog_preview(SESSION.catalog),
        **catalog_to_json(SESSION.catalog),
    }


@app.post("/api/image/load")
async def api_image_load(
    image_path: str = Form(""),
    file: UploadFile | None = File(None),
) -> dict[str, Any]:
    try:
        if file and file.filename:
            path = write_upload(file, "images")
        elif image_path.strip():
            path = Path(image_path.strip())
        else:
            raise HTTPException(status_code=400, detail="Provide image file or image_path")
        image = read_image(path)
        SESSION.image_path = path
        SESSION.config = {**SESSION.config, "image_path": str(path)}
        log_event(f"Image loaded: {path} shape={image.shape[1]}x{image.shape[0]}")
        return {
            "image_path": str(path),
            "image_url": artifact_url(path),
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
        output_dir = current_output_dir(payload.config)
        for name in ("annotations", "crops", "masks"):
            (output_dir / name).mkdir(parents=True, exist_ok=True)
        args = args_from_config(payload.config or {}, output_dir)
        args.log_callback = log_event
        SESSION.status = "running_sam"
        release_cached_models()
        log_event(
            f"SAM started: image={SESSION.image_path}, prompts={args.sam3_prompts}, "
            f"threshold={args.sam3_threshold}, long_side={args.sam3_long_side}"
        )
        start = time.time()
        candidates, stats = collect_sam3_candidates(args, [SESSION.image_path])
        log_event(f"SAM raw candidates={stats.get('raw_sam3_candidates')} kept={stats.get('sam3_candidates')}")
        write_candidate_assets(candidates, output_dir)
        log_event(f"SAM assets written: crops/masks in {output_dir}")
        overlay = draw_sam_overlay(SESSION.image_path, candidates, output_dir)
        SESSION.candidates = candidates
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


@app.post("/api/classify")
def api_classify(payload: QwenPayload) -> dict[str, Any]:
    return classify_request(payload, legacy=False)


@app.post("/api/mobileclip/prototypes")
def api_mobileclip_prototypes(payload: ConfigPayload):
    if SESSION.sam_run_lock.locked() or not SESSION.qwen_run_lock.acquire(blocking=False):
        raise HTTPException(409, "A model is already running")
    engine = None
    try:
        if SESSION.catalog is None:
            raise HTTPException(400, "Load a catalog first")
        release_cached_models()
        from mobileclip_classifier import MobileCLIPClassifier
        args = args_from_config(payload.config, current_output_dir(payload.config))
        engine = MobileCLIPClassifier(args.mobileclip_model_dir, args.device, log_event)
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
        if SESSION.catalog is None:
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
        output_dir = current_output_dir(payload.config)
        args = args_from_config(payload.config or {}, output_dir)
        args.log_callback = log_event
        if legacy:
            args.classifier_type = "qwen"
        if args.classifier_type not in {"qwen", "mobileclip2"}:
            raise HTTPException(400, "Unknown classifier type")
        release_cached_models()
        SESSION.status = "running_qwen"
        model_label = str(args.mobileclip_model_dir) if args.classifier_type == "mobileclip2" else (args.siliconflow_model if args.qwen_backend == "siliconflow" else str(args.qwen_model_dir))
        log_event(
            f"Classification started: classifier={args.classifier_type}, model={model_label}, "
            f"selected={len(candidates)}, thinking={args.qwen_enable_thinking}"
        )
        start = time.time()
        classify_candidates(args, SESSION.catalog, candidates)
        log_event("Qwen classification raw pass complete. Starting duplicate merge.")
        included_ids = post_dedupe_valid(candidates)
        log_event(f"Qwen duplicate merge complete: counted={len(included_ids)}, total_rows={len(candidates)}")
        rows = [row_from_candidate(c, included_ids) for c in candidates]
        for row in rows:
            log_event(
                f"Qwen row: candidate={row.get('instance_id')}, count={row.get('count_included')}, "
                f"name={row.get('name') or '-'}, spec={row.get('spec') or '-'}, status={row.get('status') or '-'}"
            )
        SESSION.rows = rows
        SESSION.status = "idle"
        log_event(f"Qwen finished in {round(time.time() - start, 2)}s rows={len(rows)}")
        return {
            "seconds": round(time.time() - start, 2),
            "rows": rows,
            "names": SESSION.catalog.names,
            "specs_by_name": catalog_to_json(SESSION.catalog)["specs_by_name"],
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
            "uses_reference_images": any(row.get("classifier_type") == "mobileclip2" for row in rows),
            "classifier_types": sorted({row.get("classifier_type", "qwen") for row in rows}),
            "qwen_backend": ({**SESSION.config, **(payload.config or {})}).get("qwen_backend", "transformers"),
            "gpu": gpu_stats(),
        }
        (output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        SESSION.rows = rows
        return {
            "output_dir": str(output_dir),
            "jsonl": str(output_dir / "text_prompt_detections.jsonl"),
            "xlsx": str(output_dir / "text_prompt_count.xlsx"),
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
    SESSION.image_path = None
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
    uvicorn.run(app, host=cli.host, port=cli.port)
