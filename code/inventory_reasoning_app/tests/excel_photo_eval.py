"""Reproducible evaluation on embedded inventory workbook photos, never test/3."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from types import SimpleNamespace
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw
import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))

from run_text_prompt_count import build_text_catalog, collect_sam3_candidates, write_candidate_assets, clear_cuda

WORKBOOK = ROOT / "data" / "密集库1-8库1层.xlsx"
OUTPUT = ROOT / "outputs" / "excel_text_embedding_eval"
# Bind provisional labels to the exact pre-prediction segmentation output. A new
# segmentation run needs fresh visual labeling, even if candidate ids coincide.
LABELED_CANDIDATES_SHA256 = "ff9445e17dac14c6606ee8407c4c741d502e1e7ae1edd76002e9640e3f1b276f"


def preview():
    catalog = build_text_catalog(WORKBOOK, "Sheet2")
    by_cell = {}
    for item in catalog.items:
        for cell in item.photo_cells:
            info = by_cell.setdefault(cell, {"location": item.location, "names": []})
            if item.name not in info["names"]:
                info["names"].append(item.name)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cols, width, height = 4, 320, 260
    cells = sorted(catalog.image_map, key=lambda c: int(c[1:]))
    contact = Image.new("RGB", (cols * width, ((len(cells) + cols - 1) // cols) * height), "white")
    draw = ImageDraw.Draw(contact)
    with ZipFile(WORKBOOK) as archive:
        for index, cell in enumerate(cells):
            image = Image.open(io.BytesIO(archive.read(catalog.image_map[cell]))).convert("RGB")
            image.thumbnail((width - 12, height - 42))
            x, y = (index % cols) * width, (index // cols) * height
            contact.paste(image, (x + (width - image.width) // 2, y + 30))
            draw.text((x + 6, y + 5), f"{cell}  location={by_cell.get(cell, {}).get('location', '?')}", fill="black")
    contact.save(OUTPUT / "workbook_photo_overview.jpg", quality=88)
    (OUTPUT / "photo_index.json").write_text(json.dumps(by_cell, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"photos": len(cells), "overview": str(OUTPUT / "workbook_photo_overview.jpg"), "index": str(OUTPUT / "photo_index.json")}, ensure_ascii=False))

def segment():
    from sam3_concept_adapter import SAM3ConceptAdapter
    if (OUTPUT / "candidates.json").exists():
        raise FileExistsError("Existing candidates and frozen labels would be overwritten; select a new output directory for a new run")
    catalog = build_text_catalog(WORKBOOK, "Sheet2")
    # Preselected visually varied tool-shelf cells before any classifier scores.
    cells = ["E25", "E31", "E39", "E41"]
    image_dir = OUTPUT / "source_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("crops", "raw_crops", "masks"):
        (OUTPUT / subdir).mkdir(parents=True, exist_ok=True)
    image_paths = []
    with ZipFile(WORKBOOK) as archive:
        for cell in cells:
            member = catalog.image_map[cell]
            output = image_dir / (cell + Path(member).suffix.lower())
            output.write_bytes(archive.read(member))
            image_paths.append(output)
    args = SimpleNamespace(sam3_model_dir=ROOT / "models/sam3/facebook_sam3", device="cuda",
        sam3_prompts="tool", sam3_threshold=.15, sam3_mask_threshold=.5,
        sam3_long_side=1024, min_area_ratio=.001, max_area_ratio=.5, dedupe_iou=.8,
        dedupe_containment=.82, max_candidates=20, log_callback=lambda text: print(text, flush=True))
    model = SAM3ConceptAdapter(model_dir=str(args.sam3_model_dir), device="cuda")
    args.sam3_adapter = model
    entries = []
    try:
        for path in image_paths:
            candidates, stats = collect_sam3_candidates(args, [path])
            write_candidate_assets(candidates, OUTPUT)
            cell = path.stem
            location = next(item.location for item in catalog.items if cell in item.photo_cells)
            for index, cand in enumerate(candidates):
                entries.append({"id": f"{cell}-{index:02d}", "cell": cell, "location": location,
                    "candidate_id": cand.instance_id, "bbox": list(cand.bbox),
                    "sam_score": cand.sam3_score,
                    "crop": str(cand.crop_path.relative_to(OUTPUT)) if cand.crop_path else None,
                    "raw_crop": str(cand.raw_crop_path.relative_to(OUTPUT)) if cand.raw_crop_path else None,
                    "asset_error": cand.asset_error})
            print(f"SEGMENTED {cell}: {len(candidates)}; raw={stats['raw_sam3_candidates']}", flush=True)
            del candidates
    finally:
        args.sam3_adapter = None
        del model
        clear_cuda()
    (OUTPUT / "candidates.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    cols, width, height = 5, 240, 220
    contact = Image.new("RGB", (cols * width, ((len(entries) + cols - 1) // cols) * height or height), "white")
    draw = ImageDraw.Draw(contact)
    for index, entry in enumerate(entries):
        if not entry["raw_crop"]:
            continue
        image = Image.open(OUTPUT / entry["raw_crop"]).convert("RGB")
        image.thumbnail((width - 10, height - 30))
        x, y = (index % cols) * width, (index // cols) * height
        contact.paste(image, (x + (width - image.width) // 2, y + 25))
        draw.text((x + 5, y + 5), f"{entry['id']}  SAM={entry['sam_score']:.2f}", fill="black")
    contact.save(OUTPUT / "candidates_overview.jpg", quality=90)
    print(f"SEGMENTATION_DONE candidates={len(entries)}", flush=True)


def white_overview():
    entries = json.loads((OUTPUT / "candidates.json").read_text(encoding="utf-8"))
    for cell in dict.fromkeys(entry["cell"] for entry in entries):
        group = [entry for entry in entries if entry["cell"] == cell]
        cols, width, height = 4, 300, 285
        contact = Image.new("RGB", (cols * width, ((len(group) + cols - 1) // cols) * height), "white")
        draw = ImageDraw.Draw(contact)
        for index, entry in enumerate(group):
            if not entry["crop"]:
                continue
            img = Image.open(OUTPUT / entry["crop"]).convert("RGB")
            img.thumbnail((width - 12, height - 32))
            x, y = index % cols * width, index // cols * height
            contact.paste(img, (x + (width - img.width) // 2, y + 27))
            draw.text((x + 5, y + 5), entry["id"], fill="black")
        contact.save(OUTPUT / f"{cell}_white_candidates.jpg", quality=93)
        print(f"WHITE_CONTACT {cell} {len(group)}", flush=True)


def score():
    from mobileclip_classifier import MobileCLIPClassifier
    candidate_path = OUTPUT / "candidates.json"
    if hashlib.sha256(candidate_path.read_bytes()).hexdigest() != LABELED_CANDIDATES_SHA256:
        raise ValueError("Segmentation changed; review and freeze new labels before scoring")
    entries = json.loads(candidate_path.read_text(encoding="utf-8"))
    index = json.loads((OUTPUT / "photo_index.json").read_text(encoding="utf-8"))
    labels_path = OUTPUT / "labels_pre_predictions.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))["labels"]
    if len(labels) != 17 or not set(labels) <= {item["id"] for item in entries}:
        raise ValueError("Frozen labels do not match this segmentation run")
    for entry in entries:
        if entry["id"] in labels and labels[entry["id"]] not in index[entry["cell"]]["names"]:
            raise ValueError("Frozen label is not in its location candidate list")
    names = sorted({name for entry in entries for name in index[entry["cell"]]["names"]})
    names_index = {name: i for i, name in enumerate(names)}
    engine = MobileCLIPClassifier(ROOT / "models/mobileclip2/MobileCLIP2-S4", "cuda")
    try:
        # Pure Excel Chinese names: exactly one text prompt per name, no image
        # references, no English substitution, no spec or Qwen-generated text.
        vectors = np.stack([engine.text_vector([name]) for name in names])
        query_vectors = []
        results = []
        threshold = .25
        for index_num, item in enumerate(entries):
            if not item["crop"]:
                raise ValueError(f"Invalid crop for {item['id']}: {item['asset_error']}")
            q = engine.image_vector(OUTPUT / item["crop"])
            query_vectors.append(q)
            candidates = index[item["cell"]]["names"]
            sims = [(name, float(vectors[names_index[name]] @ q)) for name in candidates]
            sims.sort(key=lambda pair: -pair[1])
            best_name, best_score = sims[0]
            truth = labels.get(item["id"])
            results.append({
                "id": item["id"], "cell": item["cell"], "location": item["location"],
                "crop": item["crop"], "bbox": item["bbox"], "sam_score": item["sam_score"],
                "ground_truth_visual_unconfirmed": truth,
                "candidates": candidates,
                "ranking": [{"name": name, "similarity": round(value, 6)} for name, value in sims],
                "top1_name": best_name, "top1_similarity": round(best_score, 6),
                "passes_threshold": bool(best_score >= threshold),
                "top1_correct": None if truth is None else best_name == truth,
                "top5_correct": None if truth is None else truth in [x[0] for x in sims[:5]],
            })
            if index_num % 20 == 0:
                print(f"TEXT_SIMILARITY {index_num+1}/{len(entries)}", flush=True)
    finally:
        del engine
        clear_cuda()
    np.savez_compressed(OUTPUT / "text_image_embeddings.npz",
        text_names=np.asarray(names), text_vectors=vectors,
        candidate_ids=np.asarray([x["id"] for x in entries]),
        image_vectors=np.asarray(query_vectors))
    evaluated = [x for x in results if x["ground_truth_visual_unconfirmed"] is not None]
    passed = [x for x in evaluated if x["passes_threshold"]]
    by_location = {}
    for row in evaluated:
        group = by_location.setdefault(row["location"], {"samples": 0, "top1_correct": 0, "accepted": 0, "accepted_correct": 0})
        group["samples"] += 1
        group["top1_correct"] += int(row["top1_correct"])
        group["accepted"] += int(row["passes_threshold"])
        group["accepted_correct"] += int(row["passes_threshold"] and row["top1_correct"])
    summary = {
        "workbook": "data/密集库1-8库1层.xlsx", "sheet": "Sheet2",
        "source_cells": list(dict.fromkeys(x["cell"] for x in entries)),
        "raw_sam_crops": len(entries), "evaluated": len(evaluated),
        "unlabeled": len(entries) - len(evaluated),
        "top1_correct": sum(x["top1_correct"] for x in evaluated),
        "top5_correct": sum(x["top5_correct"] for x in evaluated),
        "threshold": threshold, "accepted": len(passed),
        "accepted_correct": sum(x["top1_correct"] for x in passed),
        "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        "workbook_sha256": hashlib.sha256(WORKBOOK.read_bytes()).hexdigest(),
        "text_prompt": "exact Excel Chinese name only",
        "candidate_scope": "names listed for same Excel location; simulated backend",
        "classifier": "MobileCLIP2-S4 image-to-text cosine; no image prototypes",
        "by_location": by_location,
    }
    (OUTPUT / "predictions.json").write_text(json.dumps({"summary": summary, "rows": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    global OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["preview", "segment", "white-overview", "score"])
    parser.add_argument("--output", type=Path, default=OUTPUT, help="输出目录；新分割请使用新的目录")
    args = parser.parse_args()
    OUTPUT = args.output.resolve()
    if args.phase == "preview":
        preview()
    elif args.phase == "segment":
        segment()
    elif args.phase == "white-overview":
        white_overview()
    elif args.phase == "score":
        score()


if __name__ == "__main__":
    main()
