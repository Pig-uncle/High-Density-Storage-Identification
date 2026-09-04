from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inventory_count.catalog import build_catalog
from inventory_count.env import configure_runtime_env, repo_root
from inventory_count.models import SigLIPMatcher
from sam3_concept_adapter import SAM3ConceptAdapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAM3-only concept segmentation candidates")
    parser.add_argument("--catalog-xlsx", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prompts", default="hammer,tool,sledgehammer", help="Comma-separated SAM3 English concept prompts")
    parser.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threshold", default=0.25, type=float)
    parser.add_argument("--mask-threshold", default=0.5, type=float)
    parser.add_argument("--dedupe-iou", default=0.80, type=float)
    parser.add_argument("--dedupe-containment", default=0.82, type=float)
    parser.add_argument("--min-area-ratio", default=0.005, type=float, help="Drop candidates whose bbox area is below this image-area ratio")
    parser.add_argument("--max-area-ratio", default=0.85, type=float, help="Drop candidates whose bbox area is above this image-area ratio")
    parser.add_argument("--top-k", default=5, type=int)
    parser.add_argument("--catalog-image-dir", type=Path, default=repo_root() / "data" / "inventory_dataset" / "catalog_images")
    parser.add_argument("--siglip-model", default="google/siglip-base-patch16-224")
    parser.add_argument("--siglip-cache", type=Path, default=repo_root() / ".cache" / "inventory_count" / "catalog_siglip_embeddings.npz")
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


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom else 0.0


def containment(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    min_area = min(area_a, area_b)
    return inter / min_area if min_area else 0.0


def dedupe(candidates: list[dict], iou_threshold: float, containment_threshold: float) -> list[dict]:
    kept = []
    for cand in sorted(candidates, key=lambda item: item["score"], reverse=True):
        if any(iou(cand["bbox"], old["bbox"]) >= iou_threshold or containment(cand["bbox"], old["bbox"]) >= containment_threshold for old in kept):
            continue
        kept.append(cand)
    return kept


def filter_candidates(candidates: list[dict], image_shape: tuple[int, int], min_area_ratio: float, max_area_ratio: float) -> list[dict]:
    h, w = image_shape
    image_area = max(1, h * w)
    kept = []
    for cand in candidates:
        x1, y1, x2, y2 = cand["bbox"]
        area_ratio = max(0, x2 - x1) * max(0, y2 - y1) / image_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        cand["area_ratio"] = float(area_ratio)
        kept.append(cand)
    return kept


def crop(image: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 8) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    return image[y1:y2, x1:x2]


def annotate(image: np.ndarray, rows: list[dict]) -> np.ndarray:
    out = image.copy()
    colors = [(0, 0, 255), (0, 255, 255), (255, 0, 255), (0, 255, 0)]
    for idx, row in enumerate(rows):
        color = colors[idx % len(colors)]
        mask = row.get("_mask")
        if mask is not None:
            overlay = np.zeros_like(out)
            overlay[:, :] = color
            out = np.where(mask[:, :, None] > 0, (out * 0.55 + overlay * 0.45).astype("uint8"), out)
        x1, y1, x2, y2 = row["bbox"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        label = f"{row['prompt']} {row['sam3_score']:.2f} | {row.get('name', '')}"
        cv2.putText(out, label, (x1, max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return out


def main() -> int:
    configure_runtime_env()
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = args.output_dir / "masks"
    ann_dir = args.output_dir / "annotations"
    masks_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    image = read_image(args.image)
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    sam = SAM3ConceptAdapter(device=None if args.device == "auto" else args.device)
    raw_candidates = []
    for prompt in prompts:
        raw_candidates.extend(sam.segment_text(image, prompt, threshold=args.threshold, mask_threshold=args.mask_threshold))
    filtered_candidates = filter_candidates(raw_candidates, image.shape[:2], args.min_area_ratio, args.max_area_ratio)
    candidates = dedupe(filtered_candidates, args.dedupe_iou, args.dedupe_containment)

    catalog = build_catalog(args.catalog_xlsx, args.catalog_image_dir)
    matcher = SigLIPMatcher(args.siglip_model, device=args.device, cache_path=args.siglip_cache)
    matcher.build_catalog_cache([(item.item_id, item.example_image, f"{item.name} {item.spec}") for item in catalog.items])

    rows = []
    item_records = [(item.item_id, f"{item.name} {item.spec}") for item in catalog.items]
    for idx, cand in enumerate(candidates):
        visual_scores = matcher.score_items(crop(image, cand["bbox"]), item_records)
        ranked = sorted(zip(catalog.items, visual_scores), key=lambda item: item[1], reverse=True)
        top = [
            {"name": item.name, "spec": item.spec, "visual_score": round(float(score), 4)}
            for item, score in ranked[: args.top_k]
        ]
        best = ranked[0][0] if ranked else None
        mask_name = f"{args.image.stem}_{idx:04d}.png"
        write_image(masks_dir / mask_name, cand["mask"].astype("uint8") * 255)
        row = {
            "image": args.image.name,
            "instance_id": f"{args.image.stem}_{idx:04d}",
            "prompt": cand["prompt"],
            "sam3_score": round(float(cand["score"]), 4),
            "area_ratio": round(float(cand.get("area_ratio", 0.0)), 5),
            "bbox": [int(v) for v in cand["bbox"]],
            "mask_path": str(masks_dir / mask_name),
            "name": best.name if best else "",
            "spec": best.spec if best else "",
            "top_candidates": top,
            "_mask": cand["mask"],
        }
        rows.append(row)

    with (args.output_dir / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps({k: v for k, v in row.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
    write_image(ann_dir / args.image.name, annotate(image, rows))
    manifest = {
        "status": "complete",
        "mode": "sam3_only_concept",
        "image": str(args.image),
        "prompts": prompts,
        "raw_candidates": len(raw_candidates),
        "filtered_candidates": len(filtered_candidates),
        "candidates": len(rows),
        "min_area_ratio": args.min_area_ratio,
        "max_area_ratio": args.max_area_ratio,
        "seconds": round(time.time() - start, 2),
    }
    (args.output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
