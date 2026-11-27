"""Exhaustively compare single words and unordered pairs on checked image points.

This uses previously inferred candidate boxes/masks and reproduces WebUI's
score-sorted bbox NMS. Point coverage is a screening aid, not mask accuracy.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sam_all_location_probe import APP, OUT, PROMPTS, images


def main():
    anchors = json.loads((APP / "tests/sam_location_anchors.json").read_text(encoding="utf-8"))
    combos = [(i,) for i in range(len(PROMPTS))] + list(itertools.combinations(range(len(PROMPTS)), 2))
    summary = [{"prompts": [PROMPTS[i] for i in combo], "covered_points": 0,
                "total_points": 0, "candidates": 0, "images": []} for combo in combos]
    for image in images():
        folder = OUT / "cache" / image.stem
        entries = []
        hits = []
        for idx, prompt in enumerate(PROMPTS):
            meta_path, mask_path = folder / f"{idx:02d}.json", folder / f"{idx:02d}.npz"
            if not meta_path.exists() or not mask_path.exists():
                raise FileNotFoundError(f"Incomplete cache: {image.name} / {prompt}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with np.load(mask_path) as data:
                masks = data["masks"]
                mh, mw = masks.shape[1:]
                for j, c in enumerate(meta["candidates"]):
                    if .002 <= c["area_ratio"] <= .85:
                        entries.append((idx, c["score"], c["bbox"]))
                        hits.append([bool(masks[j, min(mh-1, int(fy*mh)), min(mw-1, int(fx*mw))])
                                     for _label, fx, fy in anchors[image.stem]])
        if entries:
            kind = np.array([e[0] for e in entries], dtype=np.int16)
            score = np.array([e[1] for e in entries])
            box = np.array([e[2] for e in entries], dtype=np.float32)
            anchor_hits = np.array(hits, dtype=bool)
            x1, y1, x2, y2 = (box[:, i] for i in range(4))
            area = np.maximum(0, x2-x1) * np.maximum(0, y2-y1)
            inter = np.maximum(0, np.minimum(x2[:, None], x2)-np.maximum(x1[:, None], x1))
            inter *= np.maximum(0, np.minimum(y2[:, None], y2)-np.maximum(y1[:, None], y1))
            union = area[:, None]+area-inter
            smallest = np.minimum(area[:, None], area)
            with np.errstate(divide="ignore", invalid="ignore"):
                duplicate = ((inter / union) >= .8) | ((inter / smallest) >= .98)
        else:
            kind, score = np.empty(0), np.empty(0)
            duplicate = np.empty((0, 0), dtype=bool)
            anchor_hits = np.empty((0, len(anchors[image.stem])), dtype=bool)
        for combo, row in zip(combos, summary):
            chosen = np.flatnonzero(np.isin(kind, combo))
            # Stable score ordering matches filter_and_dedupe in the app.
            order = chosen[np.argsort(-score[chosen], kind="stable")]
            suppressed = np.zeros(len(entries), dtype=bool)
            covered = np.zeros(len(anchors[image.stem]), dtype=bool)
            n = 0
            for i in order:
                if not suppressed[i]:
                    n += 1
                    covered |= anchor_hits[i]
                    suppressed |= duplicate[i]
            count = int(covered.sum())
            row["covered_points"] += count
            row["total_points"] += len(covered)
            row["candidates"] += n
            row["images"].append({"image": image.name, "covered": count, "total": len(covered), "candidates": n})
        print(f"ranked {image.name}", flush=True)
    summary.sort(key=lambda x: (-x["covered_points"], len(x["prompts"]), x["candidates"]))
    (OUT / "single_and_pair_ranking.json").write_text(json.dumps({"min_area": .002,
        "warning": "Point coverage is not mask accuracy and does not measure false positives.",
        "results": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in summary[:15]:
        print(f"{','.join(row['prompts'])}: {row['covered_points']}/{row['total_points']} points; {row['candidates']} candidates")


if __name__ == "__main__":
    main()
