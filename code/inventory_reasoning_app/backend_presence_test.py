"""Check each backend item against all SAM crops using image-to-text cosine.

Test adapter schema: {"location": "...", "items": [{"name": "..."}]}.
This is not a real backend contract. Scores and thresholds are uncalibrated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from mobileclip_classifier import MobileCLIPClassifier
from run_text_prompt_count import build_text_catalog, clear_cuda, collect_sam3_candidates, write_candidate_assets
from inventory_count.env import repo_root
from sam3_concept_adapter import SAM3ConceptAdapter


def mock_inventory_for_location(catalog, location):
    """Simulate a backend response from the already-loaded local inventory catalog."""
    if not isinstance(location, str) or not location.strip():
        raise ValueError("请填写库位")
    location = location.strip()
    selected = [item for item in catalog.items if item.location == location and item.name]
    if not selected:
        raise ValueError(f"模拟清单中未找到库位 {location}")
    return {"location": location, "items": [
        {"name": item.name, "spec": item.spec or None, "item_id": item.item_id}
        for item in selected
    ]}


def verify_image_location(catalog, image_path, location):
    """Identify exact embedded workbook photos; never infer location from filename."""
    if not catalog.image_map or not catalog.source_path or not catalog.source_signature:
        return {"verified": False, "message": "当前图片与库位未核验，请人工确认。"}
    source = Path(catalog.source_path)
    stat = source.stat()
    if (stat.st_size, stat.st_mtime_ns) != tuple(catalog.source_signature):
        raise ValueError("目录表格已变化，请重新导入目录后再匹配。")
    digest = hashlib.sha256(Path(image_path).read_bytes()).digest()
    matched_cells = []
    with ZipFile(source) as archive:
        for cell, member in catalog.image_map.items():
            if hashlib.sha256(archive.read(member)).digest() == digest:
                matched_cells.append(cell)
    locations = sorted({item.location for item in catalog.items
                        if item.location and set(item.photo_cells).intersection(matched_cells)})
    if locations and location not in locations:
        raise ValueError(f"当前图片属于库位 {', '.join(locations)}，与清单库位 {location} 不一致。")
    if locations == [location]:
        return {"verified": True, "message": f"已与表格中的库位 {location} 原图核验一致。"}
    if locations:
        return {"verified": False, "message": "同一图片关联多个库位，请人工确认当前库位。"}
    return {"verified": False, "message": "当前图片不是可核验的表格原图，请人工确认库位一致。"}


def backend_items(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("后端测试数据必须是包含 items 数组的对象")
    items = []
    for item in payload["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
            raise ValueError("每个后端物资需要非空 name")
        if item.get("spec") is not None and not isinstance(item["spec"], str):
            raise ValueError("规格必须是字符串或 null")
        selected = {"name": item["name"].strip(), "spec": (item.get("spec") or "").strip() or None}
        if item.get("item_id") is not None:
            selected["item_id"] = item["item_id"]
        items.append(selected)
    return items


def validate_source_location(payload, catalog, cell):
    locations = {item.location for item in catalog.items if cell in item.photo_cells and item.location}
    if len(locations) != 1:
        raise ValueError("照片没有唯一的表格库位，无法验证后端查询范围")
    declared = payload.get("location")
    if declared is not None and (not isinstance(declared, str) or not declared.strip() or declared.strip() not in locations):
        raise ValueError("后端库位与所选表格照片库位不一致")


def match_each_item(engine, crops, items, threshold):
    """One result per backend item; each item compares against every crop."""
    if not math.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("阈值必须为 -1 至 1 的有限数字；它不是概率")
    if not items:
        return []
    if len({candidate_id for candidate_id, _ in crops}) != len(crops):
        raise ValueError("分割候选编号重复")
    for _, path in crops:
        if not Path(path).is_file():
            raise FileNotFoundError(f"分割候选图不存在: {path}")
    if not crops:
        return [{**item, "status": "not_detected", "best_similarity": None, "best_candidate_id": None,
                 "evidence_candidate_id": None, "shared_evidence": False, "shared_best_candidate": False,
                 "spec_confirmed": False, "needs_review": True}
                for item in items]
    text_vectors = {name: engine.text_vector([name]) for name in dict.fromkeys(item["name"] for item in items)}
    image_vectors = [(candidate_id, engine.image_vector(path)) for candidate_id, path in crops]
    results = []
    for item in items:
        scores = [(candidate_id, float(vector @ text_vectors[item["name"]]))
                  for candidate_id, vector in image_vectors]
        if any(not math.isfinite(score) for _, score in scores):
            raise ValueError("相似度无效，不能判断")
        candidate_id, score = max(scores, key=lambda x: x[1])
        results.append({
            **item,
            "status": "candidate_found" if score >= threshold else "not_detected",
            "best_similarity": score,
            "best_candidate_id": candidate_id,
            "evidence_candidate_id": candidate_id if score >= threshold else None,
            "spec_confirmed": False,
            "needs_review": True,
        })
    shared = Counter(row["evidence_candidate_id"] for row in results if row["evidence_candidate_id"] is not None)
    shared_best = Counter(row["best_candidate_id"] for row in results if row["best_candidate_id"] is not None)
    for row in results:
        row["shared_evidence"] = shared[row["evidence_candidate_id"]] > 1 if row["evidence_candidate_id"] else False
        row["shared_best_candidate"] = shared_best[row["best_candidate_id"]] > 1 if row["best_candidate_id"] else False
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-json", type=Path, required=True)
    parser.add_argument("--workbook-cell", help="Excel Sheet2 中的照片单元格，例如 E2")
    parser.add_argument("--image", type=Path, help="直接指定采集照片路径（例如 test/2026-11-11-2_相机/2.1.2.png），自动关联同名 _depth.png")
    parser.add_argument("--depth-image", type=Path, default=None, help="可选显式指定 Depth 图像路径")
    parser.add_argument("--no-depth-roi", action="store_true", help="禁用 Depth 前景 ROI 分割")
    parser.add_argument("--output", type=Path, required=True, help="新建测试目录，不覆盖已有文件")
    parser.add_argument("--threshold", type=float, default=.25, help="测试用余弦相似度阈值，未经校准")
    parser.add_argument("--prompts", default="lifting sling,shackle,pulley,rope,ratchet")
    parser.add_argument("--per-prompt-limit", type=int, default=10)
    args = parser.parse_args()
    if bool(args.workbook_cell) == bool(args.image):
        parser.error("请指定 --workbook-cell 或 --image（二选一）")
    if not math.isfinite(args.threshold) or not -1 <= args.threshold <= 1:
        parser.error("阈值必须为 -1 到 1 之间的有限数字")
    if args.per_prompt_limit < 1:
        parser.error("每个提示词至少保留 1 个候选")
    root = repo_root()
    payload = json.loads(args.backend_json.read_text(encoding="utf-8-sig"))
    items = backend_items(payload)
    if not items:
        print(json.dumps({"location": payload.get("location"), "items": []}, ensure_ascii=False))
        return 0
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.workbook_cell:
        workbook = root / "data/密集库1-8库.xlsx"
        catalog = build_text_catalog(workbook, "Sheet2")
        member = catalog.image_map.get(args.workbook_cell)
        if not member:
            raise ValueError(f"表格未找到照片: {args.workbook_cell}")
        validate_source_location(payload, catalog, args.workbook_cell)
        image_path = output / ("source_" + args.workbook_cell + Path(member).suffix)
        with ZipFile(workbook) as archive:
            image_path.write_bytes(archive.read(member))
        source_info = {"workbook": "data/密集库1-8库.xlsx", "sheet": "Sheet2", "cell": args.workbook_cell}
    else:
        image_path = args.image if args.image.is_absolute() else (root / args.image)
        if not image_path.is_file():
            raise FileNotFoundError(f"未找到图片: {image_path}")
        source_info = {"image": str(args.image)}
    prompts = [x.strip() for x in args.prompts.split(",") if x.strip()]
    if not prompts:
        raise ValueError("SAM 提示词为空")
    sam_args = SimpleNamespace(sam3_model_dir=root/"models/sam3/facebook_sam3", device="cuda",
        sam3_prompts="", sam3_threshold=.15, sam3_mask_threshold=.5, sam3_long_side=1024,
        min_area_ratio=.001, max_area_ratio=.5, dedupe_iou=.8, dedupe_containment=.82,
        max_candidates=args.per_prompt_limit, use_depth_roi=not args.no_depth_roi,
        depth_image=args.depth_image, location=str(payload.get("location") or ""),
        log_callback=lambda x: print(x, file=sys.stderr, flush=True))
    model = SAM3ConceptAdapter(model_dir=str(sam_args.sam3_model_dir), device="cuda")
    sam_args.sam3_adapter = model
    crops = []
    segmentation = []
    try:
        for i, prompt in enumerate(prompts):
            sam_args.sam3_prompts = prompt
            candidates, stats = collect_sam3_candidates(sam_args, [image_path])
            folder = output / f"prompt_{i+1:02d}"
            for subdir in ("crops", "raw_crops", "masks"):
                (folder / subdir).mkdir(parents=True, exist_ok=True)
            write_candidate_assets(candidates, folder)
            for cand in candidates:
                if not cand.crop_path or cand.asset_error:
                    raise ValueError(f"SAM 无效掩码: {cand.asset_error}")
                crops.append((cand.instance_id, cand.crop_path))
            segmentation.append({"prompt": prompt, **stats})
            del candidates
    finally:
        sam_args.sam3_adapter = None
        del model
        clear_cuda()
    engine = None
    try:
        if crops:
            engine = MobileCLIPClassifier(root/"models/mobileclip2/MobileCLIP2-S4", "cuda")
        results = match_each_item(engine, crops, items, args.threshold)
    finally:
        del engine
        clear_cuda()
    for row in results:
        evidence = next((p for candidate_id, p in crops if candidate_id == row["evidence_candidate_id"]), None)
        row["evidence_crop"] = evidence.relative_to(output).as_posix() if evidence else None
    result = {
        "scope": "simulated_backend_list", "location": payload.get("location"),
        "source": source_info,
        "score_type": "uncalibrated_image_text_cosine", "threshold": args.threshold,
        "notes": ["仅表示相似度候选，须复核；未检出不等于不存在", "文字使用后端名称原文，不使用图像原型",
                  "单个分割候选可能对应多个名称，不能据此确认两种物资均存在",
                  "暂不输出清单外未知物品"],
        "segmentation": segmentation, "candidate_count": len(crops), "items": results,
    }
    (output/"presence_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
