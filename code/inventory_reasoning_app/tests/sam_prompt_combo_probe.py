"""Compare prompt combinations using the same collection path as the WebUI."""
from __future__ import annotations

import argparse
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
from run_text_prompt_count import clear_cuda, collect_sam3_candidates, read_image, resize_long_side
from sam3_concept_adapter import SAM3ConceptAdapter

IMAGE = ROOT / "test/2.1.1.png"
OUT = ROOT / "outputs/sam_prompt_roi_probe/combinations"
ROI = (60, 675, 1601, 1167)
COMBINATIONS = [
    ["tool"], ["industrial tool"], ["equipment"],
    ["industrial tool", "red hook"],
    ["industrial tool", "ratchet puller"],
    ["industrial tool", "rope", "red hook"],
]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    source = read_image(IMAGE)
    x1, y1, x2, y2 = ROI
    model = SAM3ConceptAdapter(model_dir=str(ROOT / "models/sam3/facebook_sam3"), device="cuda")
    report = {"source": "test/2.1.1.png", "roi_original_xyxy": ROI,
              "note": "SAM runs on the full image; only the displayed/evaluated region is cropped.", "runs": []}
    try:
        small, _, _ = resize_long_side(source, 1600)
        raw = model.segment_text(small, "hook", threshold=.15, mask_threshold=.5)
        ratios = [max(0, a["bbox"][2]-a["bbox"][0]) * max(0, a["bbox"][3]-a["bbox"][1]) /
                  (small.shape[0] * small.shape[1]) for a in raw]
        report["hook_area_audit"] = {"raw": len(ratios), "below_min_0_005": sum(v < .005 for v in ratios),
                                      "above_max_0_85": sum(v > .85 for v in ratios), "ratios": ratios}
        del raw
        for index, prompts in enumerate(COMBINATIONS):
            args = argparse.Namespace(sam3_adapter=model, sam3_model_dir=ROOT / "models/sam3/facebook_sam3",
                device="cuda", sam3_prompts=",".join(prompts), sam3_long_side=1600,
                sam3_threshold=.15, sam3_mask_threshold=.5, min_area_ratio=.005, max_area_ratio=.85,
                dedupe_iou=.8, dedupe_containment=.98, max_candidates=0)
            started = time.perf_counter()
            candidates, stats = collect_sam3_candidates(args, [IMAGE])
            elapsed = time.perf_counter() - started
            overlay = source[y1:y2, x1:x2].copy()
            colors = [(0,255,255),(0,128,255),(255,255,0),(255,0,255),(0,255,0),(255,0,0)]
            rows = []
            for n, cand in enumerate(candidates):
                region = cand.mask[y1:y2, x1:x2].astype(bool)
                inside = int(np.count_nonzero(region))
                if inside < 30:
                    continue
                total = int(np.count_nonzero(cand.mask))
                col = np.array(colors[n % len(colors)], dtype=np.float32)
                overlay[region] = (overlay[region].astype(np.float32)*.55 + col*.45).astype(np.uint8)
                ys, xs = np.where(region)
                cv2.putText(overlay, str(n), (int(xs.min()), max(22, int(ys.min())+22)),
                            cv2.FONT_HERSHEY_SIMPLEX, .75, colors[n % len(colors)], 2, cv2.LINE_AA)
                rows.append({"number": n, "prompt": cand.prompt, "score": cand.sam3_score,
                             "bbox": cand.bbox, "roi_fraction": inside / max(total, 1)})
            cv2.imencode(".jpg", overlay)[1].tofile(str(OUT / f"{index:02d}.jpg"))
            record = {"index": index, "prompts": prompts, "raw": stats["raw_sam3_candidates"],
                      "retained_full_image": stats["sam3_candidates"], "intersects_roi": len(rows),
                      "strongly_in_roi": sum(r["roi_fraction"] >= .5 for r in rows),
                      "collection_seconds_model_loaded": round(elapsed, 3), "detections": rows}
            report["runs"].append(record)
            print(json.dumps({k: v for k, v in record.items() if k != "detections"}, ensure_ascii=False), flush=True)
            del candidates, overlay
    finally:
        del model
        clear_cuda()
    report["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    (OUT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    sheet = Image.new("RGB", (1500, math.ceil(len(COMBINATIONS)/2)*285), "white")
    draw = ImageDraw.Draw(sheet)
    for i, prompts in enumerate(COMBINATIONS):
        tile = Image.open(OUT / f"{i:02d}.jpg").convert("RGB")
        tile.thumbnail((740, 250))
        x, y = (i % 2)*750, (i // 2)*285
        sheet.paste(tile, (x, y+28))
        draw.text((x+5, y+5), f"#{i}: {', '.join(prompts)}", fill="black")
    sheet.save(OUT / "comparison.jpg", quality=94)


if __name__ == "__main__":
    main()
