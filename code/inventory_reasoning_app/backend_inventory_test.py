"""Read-only test: match SAM crops against an explicitly supplied backend list.

The JSON schema below is a local test adapter, NOT a real backend contract:
    {"items": [{"name": "吊装带", "spec": "8T", "item_id": "optional"}]}
Empty/missing spec means the backend only supplied a name. It does not confirm
any catalog specification. The similarity threshold is uncalibrated.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from mobileclip_classifier import MobileCLIPClassifier
from run_text_prompt_count import build_text_catalog, clear_cuda
from inventory_count.env import repo_root


def resolve_backend_items(payload, catalog):
    """Map only exact backend names/specs to existing catalog prototypes."""
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("后端测试数据必须是包含 items 数组的对象；请根据实际接口编写适配器")
    keys_to_backend = {}
    for entry in payload["items"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"].strip():
            raise ValueError("后端 items 的每一项必须包含非空 name")
        name = entry["name"].strip()
        spec = entry.get("spec")
        if spec is not None and not isinstance(spec, str):
            raise ValueError("后端 spec 必须是字符串或 null")
        spec = (spec or "").strip()
        candidates = [item for item in catalog.by_name.get(name, []) if not spec or item.spec == spec]
        if not candidates:
            raise ValueError(f"后端名称/规格无法精确对应当前表格: {name} / {spec or '未指定'}")
        source = {"name": name, "spec": spec or None}
        if entry.get("item_id") is not None:
            source["item_id"] = entry["item_id"]
        for item in candidates:
            records = keys_to_backend.setdefault((item.name, item.spec), [])
            if source not in records:
                records.append(source)
    return keys_to_backend


def validate_threshold(threshold):
    if not math.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("相似度阈值必须是 -1 到 1 之间的有限数字")


def match_crops(engine, crops, backend_items, threshold, alpha=.5):
    """Return passing matches only; rejected crops generate no object feedback."""
    validate_threshold(threshold)
    if not backend_items:
        return []
    results = []
    for candidate_id, crop in crops:
        if not Path(crop).is_file():
            raise FileNotFoundError(f"白底候选图不存在: {crop}")
        ranked = engine.rank(crop, alpha=alpha, allowed_keys=backend_items.keys())["fusion"]
        if not ranked:
            raise RuntimeError("后端物品未能映射到有效原型；没有回退到完整清单")
        best = ranked[0]
        score = float(best["fusion_score"])
        if not math.isfinite(score):
            raise ValueError("原型相似度无效，不能判断是否通过")
        if score < threshold:
            continue
        key = (best["name"], best["spec"])
        if key not in backend_items:
            raise RuntimeError("分类器返回了后端清单之外的类别")
        results.append({
            "instance_id": candidate_id,
            "name": best["name"],
            "prototype_spec_candidate": best["spec"] or None,
            "spec_confirmed": False,
            "similarity": score,
            "prototype_source": best["prototype_source"],
            "backend_items": backend_items[key],
            "needs_review": True,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-json", required=True, type=Path, help="模拟/已适配后端返回 JSON")
    image = parser.add_mutually_exclusive_group(required=True)
    image.add_argument("--image", type=Path, help="真实图片；先运行 SAM 生成白底候选")
    image.add_argument("--crops", type=Path, nargs="+", help="已有 SAM 白底裁剪图")
    parser.add_argument("--threshold", type=float, default=0.25, help="测试阈值，余弦相似度，不是概率；默认值未经校准")
    parser.add_argument("--alpha", type=float, default=.5)
    parser.add_argument("--prompts", default="tool", help="SAM 文本提示，仅 --image 有效")
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    args = parser.parse_args()
    validate_threshold(args.threshold)
    if not math.isfinite(args.alpha) or not 0 <= args.alpha <= 1:
        raise ValueError("图文融合权重必须在 0 到 1 之间")
    root = repo_root()
    payload = json.loads(args.backend_json.read_text(encoding="utf-8-sig"))
    catalog = build_text_catalog(root / "data/密集库1-8库.xlsx", "Sheet2")
    allowed = resolve_backend_items(payload, catalog)
    if not allowed:
        print(json.dumps({"threshold": args.threshold, "matches": []}, ensure_ascii=False))
        return 0
    import web_app
    outputs = root / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="backend_match_test_", dir=outputs) as temp:
        if args.image:
            config = web_app.load_config()
            config.update({"output_dir": temp, "device": args.device, "sam3_long_side": 768,
                           "sam3_prompts": args.prompts})
            web_app.SESSION.config = config
            web_app.SESSION.image_path = args.image.resolve()
            with contextlib.redirect_stdout(sys.stderr):
                sam = web_app.api_sam_run(web_app.SamRunPayload(config=config))
            if any(c.get("asset_error") or not c.get("crop_path") for c in sam["candidates"]):
                raise RuntimeError("SAM 有无效白底裁剪，无法完成本次测试")
            crops = [(c["instance_id"], web_app.project_path(c["crop_path"])) for c in sam["candidates"]]
        else:
            crops = [(f"crop-{i}", p.resolve()) for i, p in enumerate(args.crops, 1)]
        engine = None
        try:
            with contextlib.redirect_stdout(sys.stderr):
                engine = MobileCLIPClassifier(root / "models/mobileclip2/MobileCLIP2-S4", args.device,
                                              lambda message: print(message, file=sys.stderr))
                cache = engine.prepare(catalog, root / ".cache/mobileclip2")
                matches = match_crops(engine, crops, allowed, args.threshold, args.alpha)
        finally:
            del engine
            clear_cuda()
    print(json.dumps({"threshold": args.threshold, "score_type": "uncalibrated_cosine_similarity",
                      "cache_hit": cache["cache_hit"], "matches": matches}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
