"""Compare SAM prompts on one fixed image and a screenshot-derived ROI."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))

from run_text_prompt_count import Candidate, clear_cuda, filter_and_dedupe, read_image, resize_long_side
from sam3_concept_adapter import SAM3ConceptAdapter

IMAGE = ROOT / "test/2.1.1.png"
OUT = ROOT / "outputs/sam_prompt_roi_probe"
# Screenshot coordinates mapped back to the 1601x2135 image; approximate.
ROI = (60, 675, 1601, 1167)
PROMPTS = [
    "object", "tool", "hardware", "industrial tool", "equipment",
    "lifting equipment", "rigging", "rigging equipment",
    "sling", "lifting sling", "strap", "lifting strap",
    "rope", "rope coil", "coiled rope", "wire rope",
    "pulley", "pulley block", "lifting block",
    "hook", "red hook", "lifting hook", "shackle",
    "ratchet", "ratchet puller", "cable puller", "rope thimble",
    "package", "bag", "吊装带", "滑轮", "卸扣", "绞盘绳", "工具",
]


def main():
    if OUT.exists():
        raise FileExistsError(f"Output directory already exists: {OUT}")
    OUT.mkdir(parents=True)
    (OUT / "masks").mkdir()
    (OUT / "overlays").mkdir()
    image = read_image(IMAGE)
    height, width = image.shape[:2]
    if (width, height) != (1601, 2135):
        raise ValueError("Source image size differs from the screenshot; ROI must be checked")
    image_small, sx, sy = resize_long_side(image, 1600)
    rx1, ry1, rx2, ry2 = ROI
    scaled = (int(round(rx1 / sx)), int(round(ry1 / sy)), int(round(rx2 / sx)), int(round(ry2 / sy)))
    x1, y1, x2, y2 = scaled
    roi_img = image_small[y1:y2, x1:x2]
    if roi_img.size == 0:
        raise ValueError("ROI is empty")
    # Reference frame is stored so the approximate screenshot mapping is auditable.
    overview = image.copy()
    cv2.rectangle(overview, (rx1, ry1), (rx2 - 1, ry2 - 1), (0, 0, 255), 5)
    cv2.imencode(".jpg", overview)[1].tofile(str(OUT / "roi_reference.jpg"))
    report = {"source": "test/2.1.1.png", "roi_original_xyxy": ROI,
              "roi_scaled_xyxy": scaled, "sam_long_side": 1600,
              "sam_threshold": .15, "mask_threshold": .5,
              "min_area_ratio": .005, "max_area_ratio": .85,
              "dedupe_iou": .8, "dedupe_containment": .98,
              "note": "Full-image inference; ROI only filters the evaluation. Detections are not ground truth.",
              "runs": []}
    model = SAM3ConceptAdapter(model_dir=str(ROOT / "models/sam3/facebook_sam3"), device="cuda")
    try:
        for prompt_index, prompt in enumerate(PROMPTS):
            started = time.perf_counter()
            raw = model.segment_text(image_small, prompt, threshold=.15, mask_threshold=.5)
            candidates = []
            for idx, row in enumerate(raw):
                bx1, by1, bx2, by2 = row["bbox"]
                area_ratio = max(0, bx2 - bx1) * max(0, by2 - by1) / (image_small.shape[0] * image_small.shape[1])
                candidates.append(Candidate(IMAGE, f"{prompt_index:02d}_{idx:03d}", prompt,
                    row["score"], row["bbox"], row["mask"], area_ratio))
            kept = filter_and_dedupe(candidates, .005, .85, .8, .98, 0)
            rows = []
            masks = []
            overlay = roi_img.copy()
            colors = [(0,255,255),(0,128,255),(255,255,0),(255,0,255),(0,255,0),(255,0,0)]
            for idx, c in enumerate(kept):
                region = c.mask[y1:y2, x1:x2].astype(bool)
                mask_total = int(np.count_nonzero(c.mask))
                area_inside = int(np.count_nonzero(region))
                if area_inside < 30:
                    continue
                color = np.array(colors[idx % len(colors)], dtype=np.float32)
                overlay[region] = (overlay[region].astype(np.float32) * .55 + color * .45).astype(np.uint8)
                ys, xs = np.where(region)
                cv2.putText(overlay, str(idx), (int(xs.min()), max(14, int(ys.min())+15)),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, colors[idx % len(colors)], 2, cv2.LINE_AA)
                rows.append({"id": c.instance_id, "number": idx, "sam_score": c.sam3_score,
                             "bbox_scaled": c.bbox, "roi_pixels": area_inside,
                             "roi_fraction": area_inside / max(mask_total, 1)})
                masks.append(region.astype(np.uint8))
            masks_path = OUT / "masks" / f"{prompt_index:02d}.npz"
            arrays = np.stack(masks) if masks else np.empty((0, y2-y1, x2-x1), dtype=np.uint8)
            np.savez_compressed(masks_path, masks=arrays)
            cv2.imencode(".jpg", overlay)[1].tofile(str(OUT / "overlays" / f"{prompt_index:02d}.jpg"))
            record = {"index": prompt_index, "prompt": prompt, "raw": len(raw), "retained_full_image": len(kept),
                      "intersects_roi": len(rows), "strongly_in_roi": sum(r["roi_fraction"] >= .5 for r in rows),
                      "seconds": round(time.perf_counter()-started, 3), "detections": rows}
            report["runs"].append(record)
            print(f"{prompt_index+1}/{len(PROMPTS)} prompt={prompt!r} raw={len(raw)} full={len(kept)} roi={len(rows)} seconds={record['seconds']}", flush=True)
            del raw, candidates, kept, arrays, masks, overlay
    finally:
        del model
        clear_cuda()
    report["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    (OUT / "single_prompts.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # Contact sheets make the before/after comparisons auditable without masks being mistaken for labels.
    columns, tile_w, tile_h = 2, 750, 275
    for start in range(0, len(PROMPTS), 10):
        page = report["runs"][start:start + 10]
        sheet = Image.new("RGB", (columns*tile_w, math.ceil(len(page)/columns)*tile_h), "white")
        draw = ImageDraw.Draw(sheet)
        for pos, record in enumerate(page):
            tile = Image.open(OUT / "overlays" / f"{record['index']:02d}.jpg").convert("RGB")
            tile.thumbnail((tile_w - 10, tile_h - 32))
            x, y = pos % columns * tile_w, pos // columns * tile_h
            sheet.paste(tile, (x, y + 27))
            # Pillow default font may not render CJK; index still links to JSON.
            title = record["prompt"] if record["prompt"].isascii() else "CJK"
            draw.text((x+5, y+6), f"#{record['index']:02d} {title} roi={record['intersects_roi']}", fill="black")
        sheet.save(OUT / f"contact_{start//10}.jpg", quality=92)
    print("COMPLETE", len(report["runs"]), flush=True)


if __name__ == "__main__":
    main()
