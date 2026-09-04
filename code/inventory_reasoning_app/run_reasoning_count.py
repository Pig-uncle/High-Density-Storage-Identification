from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from openpyxl import Workbook
from PIL import Image


APP_ROOT = Path(__file__).resolve().parents[1] / "inventory_count_app"
sys.path.insert(0, str(APP_ROOT))

from inventory_count.catalog import InventoryCatalog, InventoryItem, build_catalog
from inventory_count.env import configure_runtime_env, repo_root
from inventory_count.models import SigLIPMatcher
from sam3_concept_adapter import SAM3ConceptAdapter


SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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
    top_candidates: list[dict[str, Any]] | None = None
    qwen_decision: dict[str, Any] | None = None


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description="SAM3 + SigLIP + Qwen3.5 reasoning inventory count")
    parser.add_argument("--catalog-xlsx", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path, help="Single image or directory")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--catalog-image-dir", type=Path, default=root / "data" / "inventory_dataset" / "catalog_images")
    parser.add_argument("--sheet-name", default="Sheet1")
    parser.add_argument("--sam3-model-dir", type=Path, default=root / "models" / "sam3" / "facebook_sam3")
    parser.add_argument("--candidate-mode", default="sam3", choices=["sam3", "whole-image"], help="Use SAM3 candidates or treat each input image as one candidate")
    parser.add_argument("--sam3-prompts", default="hammer,tool,sledgehammer,wrench,shackle,sling,connector")
    parser.add_argument("--sam3-threshold", default=0.25, type=float)
    parser.add_argument("--sam3-mask-threshold", default=0.5, type=float)
    parser.add_argument("--min-area-ratio", default=0.005, type=float)
    parser.add_argument("--max-area-ratio", default=0.85, type=float)
    parser.add_argument("--dedupe-iou", default=0.80, type=float)
    parser.add_argument("--dedupe-containment", default=0.82, type=float)
    parser.add_argument("--siglip-model", default="google/siglip-base-patch16-224")
    parser.add_argument("--siglip-cache", type=Path, default=root / ".cache" / "inventory_reasoning" / "catalog_siglip_embeddings.npz")
    parser.add_argument("--top-k", default=8, type=int)
    parser.add_argument("--qwen-model-dir", type=Path, default=root / "models" / "qwen" / "Qwen3.5-4B")
    parser.add_argument("--qwen-max-new-tokens", default=320, type=int)
    parser.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-images", default=0, type=int)
    parser.add_argument("--max-candidates", default=0, type=int, help="Debug limit after SAM3 dedupe; 0 means all")
    parser.add_argument("--skip-qwen", action="store_true", help="Debug only: use conservative SigLIP fallback decisions")
    parser.add_argument("--whole-image-trust-score", default=0.99, type=float, help="In whole-image mode, trust SigLIP top-1 above this score and keep Qwen as review evidence")
    return parser.parse_args()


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
    paths = sorted(p for p in path.iterdir() if p.suffix.lower() in SUPPORTED_IMAGES)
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


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def collect_sam3_candidates(args: argparse.Namespace, paths: list[Path]) -> tuple[list[Candidate], dict[str, int]]:
    sam = SAM3ConceptAdapter(model_dir=str(args.sam3_model_dir), device=None if args.device == "auto" else args.device)
    prompts = [p.strip() for p in args.sam3_prompts.split(",") if p.strip()]
    all_candidates: list[Candidate] = []
    raw_count = 0
    for image_path in paths:
        image = read_image(image_path)
        h, w = image.shape[:2]
        image_area = max(1, h * w)
        per_image: list[Candidate] = []
        for prompt in prompts:
            rows = sam.segment_text(image, prompt, threshold=args.sam3_threshold, mask_threshold=args.sam3_mask_threshold)
            raw_count += len(rows)
            for idx, row in enumerate(rows):
                bbox = tuple(int(v) for v in row["bbox"])
                x1, y1, x2, y2 = bbox
                area_ratio = max(0, x2 - x1) * max(0, y2 - y1) / image_area
                per_image.append(
                    Candidate(
                        image_path=image_path,
                        instance_id=f"{image_path.stem}_{prompt}_{idx:04d}",
                        prompt=prompt,
                        sam3_score=float(row["score"]),
                        bbox=bbox,
                        mask=row["mask"].astype("uint8"),
                        area_ratio=float(area_ratio),
                    )
                )
        all_candidates.extend(
            filter_and_dedupe(
                per_image,
                args.min_area_ratio,
                args.max_area_ratio,
                args.dedupe_iou,
                args.dedupe_containment,
                args.max_candidates,
            )
        )
    del sam
    clear_cuda()
    return all_candidates, {"raw_sam3_candidates": raw_count, "sam3_candidates": len(all_candidates)}


def collect_whole_image_candidates(paths: list[Path]) -> tuple[list[Candidate], dict[str, int]]:
    candidates: list[Candidate] = []
    for image_path in paths:
        image = read_image(image_path)
        h, w = image.shape[:2]
        mask = np.ones((h, w), dtype="uint8")
        candidates.append(
            Candidate(
                image_path=image_path,
                instance_id=f"{image_path.stem}_whole_0000",
                prompt="whole-image",
                sam3_score=1.0,
                bbox=(0, 0, w, h),
                mask=mask,
                area_ratio=1.0,
            )
        )
    return candidates, {"raw_sam3_candidates": 0, "sam3_candidates": len(candidates)}


def attach_siglip_topk(
    args: argparse.Namespace,
    catalog: InventoryCatalog,
    candidates: list[Candidate],
    crops_dir: Path,
    masks_dir: Path,
) -> None:
    matcher = SigLIPMatcher(args.siglip_model, device=args.device, cache_path=args.siglip_cache)
    matcher.build_catalog_cache([(item.item_id, item.example_image, f"{item.name} {item.spec}") for item in catalog.items])
    item_records = [(item.item_id, f"{item.name} {item.spec}") for item in catalog.items]
    image_cache: dict[Path, np.ndarray] = {}
    for idx, cand in enumerate(candidates):
        image = image_cache.get(cand.image_path)
        if image is None:
            image = read_image(cand.image_path)
            image_cache[cand.image_path] = image
        crop = crop_image(image, cand.bbox)
        crop_name = f"{cand.image_path.stem}_{idx:04d}.jpg"
        mask_name = f"{cand.image_path.stem}_{idx:04d}.png"
        cand.crop_path = crops_dir / crop_name
        cand.mask_path = masks_dir / mask_name
        write_image(cand.crop_path, crop)
        write_image(cand.mask_path, cand.mask * 255)
        scores = matcher.score_items(crop, item_records)
        ranked = sorted(zip(catalog.items, scores), key=lambda row: row[1], reverse=True)[: args.top_k]
        cand.top_candidates = [
            {
                "index": rank + 1,
                "item_id": item.item_id,
                "name": item.name,
                "spec": item.spec,
                "spec_tokens": item.spec_tokens,
                "visual_score": round(float(score), 4),
            }
            for rank, (item, score) in enumerate(ranked)
        ]
    del matcher
    clear_cuda()


class QwenJudge:
    def __init__(self, model_dir: Path, device: str, max_new_tokens: int) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.model_dir = model_dir
        self.max_new_tokens = max_new_tokens
        quantization = BitsAndBytesConfig(load_in_8bit=True)
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
        if device == "cpu":
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=torch.float32,
            )
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=True,
                quantization_config=quantization,
                device_map="auto",
                max_memory={0: "7GiB", "cpu": "24GiB"},
            )
        self.model.eval()

    def decide(self, crop_path: Path, top_candidates: list[dict[str, Any]]) -> dict[str, Any]:
        image = Image.open(crop_path).convert("RGB")
        prompt = self._prompt(top_candidates)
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
                    enable_thinking=False,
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
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        input_len = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
        generated = output_ids[:, input_len:] if input_len else output_ids
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        parsed = parse_json_object(text)
        return normalize_decision(parsed, top_candidates, raw_text=text)

    def _prompt(self, top_candidates: list[dict[str, Any]]) -> str:
        compact = [
            {
                "index": c["index"],
                "name": c["name"],
                "spec": c["spec"],
                "spec_tokens": c.get("spec_tokens", []),
                "visual_score": c["visual_score"],
            }
            for c in top_candidates
        ]
        return (
            "你是工业仓库物资识别复核员。只根据图片中的这个候选 crop 和候选列表做裁决。\n"
            "不要输出思考过程，不要解释，不要 Markdown，第一字符必须是 {，最后字符必须是 }。\n"
            "规则：\n"
            "1. 只能从候选列表中选择物资名称和规格，不能创造新类别。\n"
            "2. 如果 crop 不是一个完整独立物体、包含多个主要物体、或无法确认属于候选之一，is_valid_instance=false。\n"
            "3. 如果能确认物资名称但看不清规格文字/型号/重量/尺寸，needs_review=true。\n"
            "4. 对相近规格，不要硬判；证据不足时 needs_review=true。\n"
            "5. 只输出一个 JSON 对象，不要 Markdown。\n"
            "JSON 字段必须是：is_valid_instance, selected_index, name, spec, confidence, "
            "reason, visible_evidence, needs_review。\n"
            f"候选列表：{json.dumps(compact, ensure_ascii=False)}"
        )


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return {"_parse_error": "no_json_object", "_raw_text": text}
    try:
        return json.loads(match.group(0))
    except Exception as exc:
        return {"_parse_error": repr(exc), "_raw_text": text}


def normalize_decision(parsed: dict[str, Any], top_candidates: list[dict[str, Any]], raw_text: str = "") -> dict[str, Any]:
    by_index = {int(c["index"]): c for c in top_candidates}
    try:
        selected_index = int(parsed.get("selected_index", 0))
    except Exception:
        selected_index = 0
    selected = by_index.get(selected_index) or (top_candidates[0] if top_candidates else None)
    parse_error = parsed.get("_parse_error", "")
    valid = bool(parsed.get("is_valid_instance", selected is not None))
    confidence = parsed.get("confidence", 0.0)
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except Exception:
        confidence = 0.0
    if parse_error and selected is not None:
        confidence = float(selected.get("visual_score", confidence))
    if selected is None:
        valid = False
    return {
        "is_valid_instance": valid,
        "selected_index": int(selected["index"]) if selected else 0,
        "name": selected["name"] if selected else "",
        "spec": selected["spec"] if selected else "",
        "confidence": confidence,
        "reason": str(parsed.get("reason", parse_error or "Qwen JSON parse failed; selected SigLIP top-1 and marked for review."))[:500],
        "visible_evidence": str(parsed.get("visible_evidence", ""))[:500],
        "needs_review": bool(parsed.get("needs_review", True)) or bool(parse_error),
        "parse_error": parse_error,
        "raw_text": raw_text or parsed.get("_raw_text", ""),
    }


def fallback_decision(top_candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return normalize_decision(
        {
            "is_valid_instance": bool(top_candidates),
            "selected_index": top_candidates[0]["index"] if top_candidates else 0,
            "confidence": top_candidates[0]["visual_score"] if top_candidates else 0.0,
            "reason": "Qwen skipped; conservative SigLIP top-1 fallback.",
            "visible_evidence": "",
            "needs_review": True,
        },
        top_candidates,
    )


def attach_qwen_decisions(args: argparse.Namespace, candidates: list[Candidate]) -> None:
    if args.skip_qwen:
        for cand in candidates:
            cand.qwen_decision = fallback_decision(cand.top_candidates or [])
        return
    judge = QwenJudge(args.qwen_model_dir, args.device, args.qwen_max_new_tokens)
    for cand in candidates:
        if cand.crop_path is None:
            cand.qwen_decision = fallback_decision(cand.top_candidates or [])
            continue
        try:
            cand.qwen_decision = judge.decide(cand.crop_path, cand.top_candidates or [])
        except Exception as exc:
            decision = fallback_decision(cand.top_candidates or [])
            decision["parse_error"] = repr(exc)
            decision["reason"] = f"Qwen decision failed; fallback used: {exc!r}"[:500]
            cand.qwen_decision = decision
    del judge
    clear_cuda()


def recover_whole_image_decisions(args: argparse.Namespace, candidates: list[Candidate]) -> None:
    if args.candidate_mode != "whole-image":
        return
    for cand in candidates:
        top = (cand.top_candidates or [])
        if not top:
            continue
        top1 = top[0]
        top1_score = float(top1.get("visual_score", 0.0))
        if top1_score < args.whole_image_trust_score:
            continue
        decision = cand.qwen_decision or {}
        qwen_selected_index = int(decision.get("selected_index", 0) or 0)
        if decision.get("is_valid_instance") and qwen_selected_index == int(top1["index"]):
            continue
        reason = decision.get("reason", "")
        if qwen_selected_index and qwen_selected_index != int(top1["index"]):
            reason = f"Whole-image catalog mode trusted SigLIP exact top-1 over Qwen selected_index={qwen_selected_index}. Qwen reason: {reason}"
        elif not decision.get("is_valid_instance"):
            reason = f"Whole-image catalog mode recovered a catalog sample from SigLIP exact top-1. Qwen reason: {reason}"
        cand.qwen_decision = {
            "is_valid_instance": True,
            "selected_index": int(top1["index"]),
            "name": top1["name"],
            "spec": top1["spec"],
            "confidence": top1_score,
            "reason": reason[:500],
            "visible_evidence": decision.get("visible_evidence", ""),
            "needs_review": True,
            "parse_error": decision.get("parse_error", ""),
            "raw_text": decision.get("raw_text", ""),
        }


def post_dedupe_valid(candidates: list[Candidate]) -> set[str]:
    valid = [c for c in candidates if (c.qwen_decision or {}).get("is_valid_instance")]
    kept: list[Candidate] = []
    for cand in sorted(valid, key=lambda c: ((c.qwen_decision or {}).get("confidence", 0.0), c.sam3_score), reverse=True):
        duplicate = any(
            cand.image_path == old.image_path
            and (bbox_iou(cand.bbox, old.bbox) >= 0.80 or bbox_containment(cand.bbox, old.bbox) >= 0.82)
            for old in kept
        )
        if not duplicate:
            kept.append(cand)
    return {c.instance_id for c in kept}


def row_from_candidate(cand: Candidate, included_ids: set[str]) -> dict[str, Any]:
    decision = cand.qwen_decision or fallback_decision(cand.top_candidates or [])
    status = "review_required" if decision.get("needs_review") else "auto_spec"
    if not decision.get("is_valid_instance"):
        status = "invalid_candidate"
    return {
        "image": cand.image_path.name,
        "instance_id": cand.instance_id,
        "count_included": cand.instance_id in included_ids,
        "name": decision.get("name", ""),
        "spec": decision.get("spec", ""),
        "status": status,
        "confidence": round(float(decision.get("confidence", 0.0)), 4),
        "sam3_prompt": cand.prompt,
        "sam3_score": round(cand.sam3_score, 4),
        "area_ratio": round(cand.area_ratio, 5),
        "bbox": [int(v) for v in cand.bbox],
        "crop_path": str(cand.crop_path or ""),
        "mask_path": str(cand.mask_path or ""),
        "qwen_reason": decision.get("reason", ""),
        "visible_evidence": decision.get("visible_evidence", ""),
        "needs_review": bool(decision.get("needs_review")),
        "parse_error": decision.get("parse_error", ""),
        "qwen_raw_text": decision.get("raw_text", ""),
        "top_candidates": cand.top_candidates or [],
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
            if mask_path and mask_path.exists():
                mask = read_image(mask_path)
                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                overlay = canvas.copy()
                overlay[mask > 0] = color
                canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
            label = f"{row['name']} | {row['status']} | {row['confidence']:.2f}"
            cv2.putText(canvas, label, (x1, max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
        write_image(output_dir / "annotations" / path.name, canvas)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_workbook(path: Path, rows: list[dict[str, Any]], catalog: InventoryCatalog) -> None:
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
        "confidence",
        "sam3_prompt",
        "sam3_score",
        "bbox",
        "crop_path",
        "mask_path",
        "qwen_reason",
        "visible_evidence",
    ]
    detail.append(headers)
    for row in rows:
        detail.append([row.get(h, json.dumps(row.get(h), ensure_ascii=False)) if h != "bbox" else json.dumps(row["bbox"]) for h in headers])

    summary = wb.create_sheet("物资汇总")
    summary.append(["name", "spec", "count", "review_count", "avg_confidence"])
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["count_included"]:
            grouped.setdefault((row["name"], row["spec"]), []).append(row)
    for (name, spec), group in sorted(grouped.items()):
        review_count = sum(1 for row in group if row["status"] != "auto_spec")
        avg = sum(float(row["confidence"]) for row in group) / max(1, len(group))
        summary.append([name, spec, len(group), review_count, avg])

    review = wb.create_sheet("待复核")
    review.append(headers)
    for row in rows:
        if row["status"] != "auto_spec":
            review.append([row.get(h, json.dumps(row.get(h), ensure_ascii=False)) if h != "bbox" else json.dumps(row["bbox"]) for h in headers])

    catalog_ws = wb.create_sheet("物资目录")
    catalog_ws.append(["item_id", "row", "type", "name", "spec", "spec_tokens", "example_image"])
    for item in catalog.items:
        catalog_ws.append([item.item_id, item.row, item.item_type, item.name, item.spec, ",".join(item.spec_tokens), item.example_image or ""])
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
    start = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("annotations", "crops", "masks"):
        (args.output_dir / name).mkdir(parents=True, exist_ok=True)

    paths = image_paths(args.image, args.max_images)
    catalog = build_catalog(args.catalog_xlsx, args.catalog_image_dir, sheet_name=args.sheet_name)
    catalog.save(args.output_dir / "catalog.json")

    if args.candidate_mode == "whole-image":
        candidates, sam_stats = collect_whole_image_candidates(paths)
    else:
        candidates, sam_stats = collect_sam3_candidates(args, paths)
    attach_siglip_topk(args, catalog, candidates, args.output_dir / "crops", args.output_dir / "masks")
    attach_qwen_decisions(args, candidates)
    recover_whole_image_decisions(args, candidates)

    included_ids = post_dedupe_valid(candidates)
    rows = [row_from_candidate(cand, included_ids) for cand in candidates]
    write_jsonl(args.output_dir / "reasoning_detections.jsonl", rows)
    write_workbook(args.output_dir / "reasoning_count.xlsx", rows, catalog)
    annotate_images(paths, rows, args.output_dir)

    manifest = {
        "status": "complete",
        "mode": "sam3_siglip_qwen35_int8_reasoning",
        "candidate_mode": args.candidate_mode,
        "images": len(paths),
        "catalog_items": len(catalog.items),
        "unique_names": len(catalog.names),
        "detections": len(rows),
        "counted_instances": sum(1 for row in rows if row["count_included"]),
        "review_required": sum(1 for row in rows if row["count_included"] and row["status"] != "auto_spec"),
        "invalid_candidates": sum(1 for row in rows if row["status"] == "invalid_candidate"),
        "seconds": round(time.time() - start, 2),
        "sam3_prompts": [p.strip() for p in args.sam3_prompts.split(",") if p.strip()],
        "qwen_model_dir": str(args.qwen_model_dir),
        "qwen_int8": not args.skip_qwen and args.device != "cpu",
        "skip_qwen": args.skip_qwen,
        "gpu": gpu_stats(),
        **sam_stats,
    }
    (args.output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
