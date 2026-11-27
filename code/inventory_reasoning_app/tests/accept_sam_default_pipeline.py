"""Run the actual WebUI SAM API in an isolated process on two real photos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))
import web_app as web

OUT = ROOT / "outputs/sam_all_location_probe"
summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
expected = {row["image"]: row["settings"]["equipment_package_002"]["kept"]
            for row in summary["images"]}
web.SESSION.config = web.load_config()
assert web.SESSION.config["sam3_prompts"] == "equipment,package"
assert web.SESSION.config["min_area_ratio"] == .002
results = []
try:
    for name in ("2.1.1.png", "4.1.3.jpeg"):
        web.SESSION.image_path = ROOT / "test" / name
        target = OUT / "api_acceptance" / Path(name).stem
        response = web.api_sam_run(web.SamRunPayload(config={"output_dir": str(target)}))
        candidates = response["candidates"]
        assert len(candidates) == expected[name], (name, len(candidates), expected[name])
        assert candidates and not [c for c in candidates if c["asset_error"]]
        assert all(c["crop_url"] and c["mask_url"] for c in candidates)
        results.append({"image": name, "raw": response["raw_sam3_candidates"],
                        "retained": len(candidates), "seconds_cold": response["seconds"],
                        "overlay_url": response["overlay_url"]})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
finally:
    web.release_cached_models()
(OUT / "api_acceptance.json").write_text(json.dumps({"results": results,
    "peak_cuda_allocated_mb": round(torch.cuda.max_memory_allocated()/1024**2, 1)},
    ensure_ascii=False, indent=2), encoding="utf-8")
