"""Compare prompt configurations across the location photographs in test/."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/sam_all_location_probe"
APP = ROOT / "code/inventory_reasoning_app"
PROMPTS = ["tool", "industrial tool", "hardware", "hammer", "wrench", "hex key",
           "allen wrench", "L shaped hex key", "metal tool", "shackle", "sling",
           "connector", "gauge", "screw", "cleaner", "equipment", "box", "package", "container"]
CONFIGS = {
    "old_005": (PROMPTS[:15], .005),
    "old_002": (PROMPTS[:15], .002),
    "old_001": (PROMPTS[:15], .001),
    "industrial_005": (["industrial tool"], .005),
    "industrial_box_005": (["industrial tool", "box"], .005),
    "industrial_box_003": (["industrial tool", "box"], .003),
    "industrial_box_002": (["industrial tool", "box"], .002),
    "industrial_box_001": (["industrial tool", "box"], .001),
    "industrial_package_002": (["industrial tool", "package"], .002),
    "industrial_package_001": (["industrial tool", "package"], .001),
    "box_package_002": (["box", "package"], .002),
    "equipment_package_002": (["equipment", "package"], .002),
    "equipment_package_005": (["equipment", "package"], .005),
    "equipment_package_003": (["equipment", "package"], .003),
    "equipment_package_001": (["equipment", "package"], .001),
    "tool_package_002": (["tool", "package"], .002),
    "industrial_equipment_002": (["industrial tool", "equipment"], .002),
    "industrial_box_package_002": (["industrial tool", "box", "package"], .002),
    "industrial_box_package_001": (["industrial tool", "box", "package"], .001),
    "industrial_equipment_box_001": (["industrial tool", "equipment", "box"], .001),
    "industrial_tool_box_001": (["industrial tool", "tool", "box"], .001),
    "industrial_wrench_box_002": (["industrial tool", "wrench", "box"], .002),
    "industrial_wrench_box_001": (["industrial tool", "wrench", "box"], .001),
    "industrial_hammer_box_001": (["industrial tool", "hammer", "box"], .001),
    "industrial_metal_box_002": (["industrial tool", "metal tool", "box"], .002),
    "equipment_box_002": (["equipment", "box"], .002),
}


def images():
    return sorted((p for p in (ROOT / "test").iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"}), key=lambda p: p.name)


def make_contacts(anchors=False):
    out = OUT / ("anchors" if anchors else "originals")
    out.mkdir(parents=True, exist_ok=True)
    paths = images()
    points = json.loads((APP / "tests/sam_location_anchors.json").read_text(encoding="utf-8")) if anchors else {}
    for start in range(0, len(paths), 8):
        page = paths[start:start + 8]
        sheet = Image.new("RGB", (1600, math.ceil(len(page)/4)*570), "white")
        draw = ImageDraw.Draw(sheet)
        for i, path in enumerate(page):
            x, y = (i % 4)*400, (i // 4)*570
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((390, 530))
                px = x + (400-im.width)//2
                sheet.paste(im, (px, y+30))
                for idx, (_name, fx, fy) in enumerate(points.get(path.stem, []), start=1):
                    ax, ay = px + int(fx*im.width), y+30 + int(fy*im.height)
                    draw.ellipse((ax-5, ay-5, ax+5, ay+5), fill="yellow", outline="black", width=2)
                    draw.text((ax+6, ay-11), str(idx), fill="yellow", stroke_width=2, stroke_fill="black")
            draw.text((x+8, y+8), path.name, fill="black")
        sheet.save(out / f"page_{start//8+1}.jpg", quality=90)
    print(f"images={len(paths)} pages={(len(paths)+7)//8} out={out}")


def infer():
    # Same SAM inputs as the WebUI. Cached masks are reduced for review only;
    # bounding boxes/scores are kept at full original coordinate precision.
    sys.path.insert(0, str(APP))
    import cv2
    import numpy as np
    import torch
    from run_text_prompt_count import clear_cuda, read_image, resize_long_side
    from sam3_concept_adapter import SAM3ConceptAdapter

    model = SAM3ConceptAdapter(model_dir=str(ROOT / "models/sam3/facebook_sam3"), device="cuda")
    try:
        for image_index, path in enumerate(images()):
            source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            image = read_image(path)
            h, w = image.shape[:2]
            small, sx, sy = resize_long_side(image, 1600)
            mh, mw = max(1, h // 4), max(1, w // 4)
            folder = OUT / "cache" / path.stem
            folder.mkdir(parents=True, exist_ok=True)
            for i, prompt in enumerate(PROMPTS):
                meta_path = folder / f"{i:02d}.json"
                mask_path = folder / f"{i:02d}.npz"
                if meta_path.exists() and mask_path.exists():
                    existing = json.loads(meta_path.read_text(encoding="utf-8"))
                    if existing.get("source_sha256") != source_hash or existing.get("prompt") != prompt:
                        raise ValueError(f"Existing cache differs: {meta_path}")
                    continue
                start = time.perf_counter()
                rows = model.segment_text(small, prompt, threshold=.15, mask_threshold=.5)
                masks = np.empty((len(rows), mh, mw), dtype=np.uint8)
                records = []
                for n, row in enumerate(rows):
                    x1, y1, x2, y2 = map(int, row["bbox"])
                    bbox = [max(0, min(w, int(round(x1*sx)))), max(0, min(h, int(round(y1*sy)))),
                            max(0, min(w, int(round(x2*sx)))), max(0, min(h, int(round(y2*sy))))]
                    area = max(0, bbox[2]-bbox[0]) * max(0, bbox[3]-bbox[1]) / (w*h)
                    records.append({"bbox": bbox, "area_ratio": area, "score": float(row["score"])})
                    masks[n] = cv2.resize(row["mask"].astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST)
                np.savez_compressed(mask_path, masks=masks)
                elapsed = round(time.perf_counter()-start, 3)
                meta = {"image": path.name, "source_sha256": source_hash, "prompt": prompt,
                        "width": w, "height": h, "threshold": .15, "mask_threshold": .5,
                        "long_side": 1600, "seconds": elapsed, "candidates": records}
                meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                print(f"{image_index+1}/{len(images())} {path.name} {i+1}/{len(PROMPTS)} {prompt} raw={len(rows)} time={elapsed}s", flush=True)
                del rows, masks
                # Different prompts yield different numbers of full-resolution masks.
                # Release unused cached allocations before the next prompt so the
                # 8 GB WDDM device does not progressively spill into shared memory.
                clear_cuda()
    finally:
        print(f"peak_cuda_allocated_mb={torch.cuda.max_memory_allocated()/1024**2:.1f}", flush=True)
        del model
        clear_cuda()


def analyze(partial=False):
    import cv2
    import numpy as np
    sys.path.insert(0, str(APP))
    from run_text_prompt_count import Candidate, filter_and_dedupe, read_image

    review_dir = OUT / "review_sheets"
    review_dir.mkdir(parents=True, exist_ok=True)
    anchors = json.loads((APP / "tests/sam_location_anchors.json").read_text(encoding="utf-8"))
    if set(anchors) != {p.stem for p in images()}:
        raise ValueError("The manual anchor list does not match the test-image names")
    summary = {"settings": {name: {"prompts": prompts, "min_area": area}
                            for name, (prompts, area) in CONFIGS.items()}, "images": []}
    colors = [(40, 240, 240), (40, 150, 250), (250, 240, 40), (240, 50, 230),
              (70, 220, 70), (240, 100, 50), (200, 150, 250)]
    for path in images():
        folder = OUT / "cache" / path.stem
        if not all((folder / f"{i:02d}.json").exists() and (folder / f"{i:02d}.npz").exists()
                   for i in range(len(PROMPTS))):
            if partial:
                continue
            raise FileNotFoundError(f"Incomplete prompt cache: {path.name}")
        source = read_image(path)
        h, w = source.shape[:2]
        mh, mw = max(1, h//4), max(1, w//4)
        base = cv2.resize(source, (mw, mh), interpolation=cv2.INTER_AREA)
        candidates = {}
        times = {}
        for i, prompt in enumerate(PROMPTS):
            meta = json.loads((folder / f"{i:02d}.json").read_text(encoding="utf-8"))
            if meta["prompt"] != prompt:
                raise ValueError(f"Incorrect cached prompt in {folder}")
            with np.load(folder / f"{i:02d}.npz") as data:
                masks = data["masks"]
            candidates[prompt] = [Candidate(path, f"{i}_{n}", prompt, record["score"],
                tuple(record["bbox"]), masks[n], record["area_ratio"])
                for n, record in enumerate(meta["candidates"])]
            times[prompt] = meta["seconds"]
        page = Image.new("RGB", (1600, math.ceil(len(CONFIGS)/4)*375), "white")
        draw = ImageDraw.Draw(page)
        result = {"image": path.name, "settings": {}}
        for pos, (name, (prompts, min_area)) in enumerate(CONFIGS.items()):
            raw = [candidate for prompt in prompts for candidate in candidates[prompt]]
            kept = filter_and_dedupe(raw, min_area, .85, .8, .98, 0)
            overlay = base.copy()
            for n, cand in enumerate(kept):
                mask = cand.mask.astype(bool)
                color = np.asarray(colors[n % len(colors)], dtype=np.float32)
                overlay[mask] = (overlay[mask].astype(np.float32)*.58 + color*.42).astype(np.uint8)
            # Crop the floor-heavy full image for review; inference and NMS remain full-image.
            cropped = overlay[int(mh*.06):int(mh*.73)]
            tile = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
            tile.thumbnail((390, 330))
            x, y = (pos % 4)*400, (pos // 4)*375
            page.paste(tile, (x+(400-tile.width)//2, y+35))
            counts = {prompt: sum(c.prompt == prompt for c in kept) for prompt in prompts}
            draw.text((x+5, y+5), f"{name}  candidates={len(kept)}", fill="black")
            points = []
            for label, fx, fy in anchors[path.stem]:
                px, py = min(mw-1, int(fx*mw)), min(mh-1, int(fy*mh))
                matching = sum(bool(c.mask[py, px]) for c in kept)
                points.append({"label": label, "x": fx, "y": fy, "covering_masks": matching})
            result["settings"][name] = {"raw": len(raw), "kept": len(kept), "by_prompt": counts,
                                          "inference_cache_seconds": round(sum(times[p] for p in prompts), 3),
                                          "anchors": points}
        page.save(review_dir / f"{path.stem}.jpg", quality=93)
        summary["images"].append(result)
        print(f"analyzed {path.name}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"complete_images={len(summary['images'])}", flush=True)


def gallery(selected):
    if selected not in CONFIGS:
        raise ValueError(f"Unknown configuration: {selected}")
    names = list(CONFIGS)
    positions = [names.index("old_005"), names.index(selected)]
    paths = images()
    folder = OUT / "comparison_gallery"
    folder.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(paths), 4):
        subset = paths[start:start+4]
        sheet = Image.new("RGB", (1200, 375*len(subset)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, path in enumerate(subset):
            with Image.open(path) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
                im = im.crop((0, int(im.height*.06), im.width, int(im.height*.73)))
                im.thumbnail((390, 330))
                sheet.paste(im, ((400-im.width)//2, row*375+35))
            draw.text((5, row*375+5), f"{path.stem} original", fill="black")
            with Image.open(OUT / "review_sheets" / f"{path.stem}.jpg") as review:
                for col, pos in enumerate(positions, start=1):
                    x, y = (pos % 4)*400, (pos // 4)*375
                    tile = review.crop((x, y, x+400, y+375))
                    sheet.paste(tile, (col*400, row*375))
        sheet.save(folder / f"page_{start//4+1}.jpg", quality=94)
    print(f"gallery_images={len(paths)} pages={(len(paths)+3)//4}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["contact", "anchors", "infer", "analyze", "gallery"])
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--selected", default="industrial_package_002")
    args = parser.parse_args()
    if args.mode == "contact":
        make_contacts()
    elif args.mode == "anchors":
        make_contacts(anchors=True)
    elif args.mode == "infer":
        infer()
    elif args.mode == "analyze":
        analyze(args.partial)
    else:
        gallery(args.selected)
