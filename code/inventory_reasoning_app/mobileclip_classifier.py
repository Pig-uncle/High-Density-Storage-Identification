"""Local MobileCLIP2-S4 image/text prototype retrieval (scores are not probabilities)."""
from __future__ import annotations

import hashlib
import json
import re
import time
import importlib.metadata
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL_REVISION = "6ded45853e73bf3d0d5ccd245c3493cdd694e015"
ROOT = Path(__file__).resolve().parents[2]


class WhiteSquarePad:
    """Preserve the entire object before the official resize/center crop."""

    def __call__(self, image):
        image = image.convert("RGB")
        width, height = image.size
        if min(width, height) <= 0:
            raise ValueError("Cannot preprocess an empty image")
        side = max(width, height)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        return canvas

    def __repr__(self):
        return "WhiteSquarePad(version=1, fill=255, alignment=center)"

# Offline, reviewable translations. These do not infer invisible brands or dimensions.
ENGLISH = dict(pair.split("=", 1) for pair in """
一字螺丝刀=flat head screwdriver
三和化油清洗剂=carburetor cleaner spray can
不锈钢螺丝=stainless steel screw
世达大锤=sledgehammer
内六角扳手=L shaped hex key wrench
刨刀=planer blade
割管刀=pipe cutter
十字螺丝刀=Phillips screwdriver
卡套终端接头=compression tube fitting
卸扣=steel shackle
压力表=round pressure gauge
双头呆扳手=double open end wrench
双头梅花呆扳手=combination ring and open end wrench
反光膜=reflective film roll
可调式多机型转子放置支撑架=adjustable rotor support stand
台式砂轮机=bench grinder
台虎钳=bench vise
吊带=lifting sling
地滑轮=ground pulley
大锤=sledgehammer
密封圈=sealing ring
工具箱=toolbox
引压管=pressure tubing
弯管器=pipe bender
扭矩扳手=torque wrench
抛绳器=line throwing device
捆绑带=ratchet tie down strap
撬杠=pry bar
救生圈=life buoy ring
敲击梅花扳手=striking ring wrench
木柄小钢铲=small steel shovel with wooden handle
机械密封维修包=mechanical seal repair kit
机械维修组套工具=mechanical tool set in a case
永磁起重器=permanent magnetic lifter
注脂枪=grease gun
洗眼器5L=portable eyewash container
活动扳手=adjustable wrench
消防灭火防护服=firefighter protective clothing
消防软管卷盘=fire hose reel
液压拉拔器=hydraulic puller
热风枪=heat gun
电动压线钳=electric crimping tool
电动注脂泵=electric grease pump
电动液压钳=hydraulic crimping tool
电磨=rotary grinding tool
磁力表座=magnetic dial indicator stand
紫铜锤=copper hammer
组合套筒=socket wrench set
螺栓松动剂=penetrating lubricant spray can
角尺=engineer square ruler
角磨机=angle grinder
起重吊带=lifting sling
起重滑车轮=lifting pulley block
轴承加热器=bearing induction heater
轴承拔卸器=bearing puller
连体雨裤=waterproof chest waders
重型套筒=heavy duty socket
野外紧急应急装备=outdoor emergency equipment
铆钉枪=rivet gun
铜棒=copper rod
链条扳手=chain wrench
锉刀=metal file
锯弓=hacksaw frame
防爆两用扳手=non sparking combination wrench
防爆刨刃=non sparking scraper blade
防爆双头梅花扳手=non sparking double ring wrench
防爆套筒棘轮扳手=non sparking ratchet socket wrench
防爆扁铲=non sparking flat chisel
防爆挠性管=flexible conduit
防爆敲击开口扳手=non sparking striking open end wrench
防爆油桶=metal safety oil container
防爆消防扳手=non sparking fire hydrant wrench
防爆管钳=non sparking pipe wrench
防爆镐=non sparking pickaxe
雅马哈发电机=portable generator
青稞纸=electrical insulating paper
风向标=wind direction indicator
黄油枪=grease gun
""".strip().splitlines())
ATTRIBUTES = {"红色":"red", "黄色":"yellow", "黑色":"black", "蓝色":"blue", "绿色":"green", "圆头":"round head", "八角":"octagonal head", "木柄":"wooden handle", "纤维柄":"fiberglass handle", "塑柄":"plastic handle", "U型":"U shaped", "碳钢":"carbon steel", "铍青铜":"beryllium copper", "紫铜":"copper", "不锈钢":"stainless steel"}

def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def digest(path):
    p = Path(path)
    st = p.stat()
    h = hashlib.sha256()
    if st.st_size > 4 * 1024 * 1024:
        h.update(f"fast:{st.st_size}:{st.st_mtime_ns}:".encode())
        with p.open("rb") as f:
            h.update(f.read(65536))
            f.seek(max(0, st.st_size - 65536))
            h.update(f.read(65536))
        return h.hexdigest()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


_RESIDENT_MOBILECLIP: dict[str, "MobileCLIPClassifier"] = {}
_LABEL_INDEX_MEM_CACHE: dict[tuple, tuple["LabelPrototypeIndex", dict]] = {}


def acquire_resident_mobileclip(model_dir, device="cuda", log=print) -> "MobileCLIPClassifier":
    """Return a RAM-resident MobileCLIPClassifier, fast-swapping weights to target device."""
    key = str(Path(model_dir).resolve())
    engine = _RESIDENT_MOBILECLIP.get(key)
    if engine is None:
        engine = MobileCLIPClassifier(model_dir, device=device, log=log)
        _RESIDENT_MOBILECLIP[key] = engine
    else:
        engine.log = log
        engine.to_device(device)
    return engine


def release_resident_mobileclip(engine) -> None:
    """Offload MobileCLIP2 weights to CPU RAM so VRAM is freed while avoiding disk reloads."""
    if engine is not None and hasattr(engine, "to_device"):
        engine.to_device("cpu")

def prototype_records(catalog):
    # In-cell photos in the inventory workbook are grouped by location and
    # may show several items. They are not validated single-item prototypes.
    inventory_photos = any(item.location or item.inventory_quantity for item in catalog.items)
    mapping_path = ROOT / "data/inventory_dataset/catalog_images_cv/catalog_cv.json"
    legacy_catalog = Path(catalog.source_path).name == "密集库物资种类管理(2)_Qwen视觉描述.xlsx"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))["items"] if legacy_catalog and mapping_path.exists() else []
    records = {}
    for item in catalog.items:
        key = (item.name, item.spec)
        rec = records.setdefault(key, {"name": item.name, "spec": item.spec, "rows": [], "images": [], "texts": [], "descriptions": [], "warnings": []})
        rec["rows"].append(item.row)
        rec["descriptions"].append(item.description)
        name = ENGLISH.get(item.name)
        if name is None and item.name.startswith("防爆"):
            base = ENGLISH.get(item.name[2:])
            name = "non sparking " + base if base else None
        if not name:
            # Preserve all source categories rather than silently dropping them.
            # MobileCLIP English-text alignment may be poor for this fallback.
            name = item.name
            rec["warnings"].append(f"chinese_text_unvalidated:{item.name}")
        evidence = item.spec + " " + item.description
        attrs = [v for k, v in ATTRIBUTES.items() if k in evidence]
        texts = ([f"a photo of a {name}", f"a {name}. " + ", ".join(attrs[:8])]
                 if name != item.name else [item.name + (" " + item.spec if item.spec else "")])
        rec["texts"] = list(dict.fromkeys(rec["texts"] + texts))
        matches = [m for m in mapping if m["name"] == item.name and m["spec"] == item.spec and m["row"] == item.row]
        for m in matches:
            if not m.get("example_image"):
                rec["warnings"].append(f"missing_reference_row:{item.row}")
                continue
            basename = m["example_image"].replace("\\", "/").rsplit("/", 1)[-1]
            folder = "catalog_images_cv" if "/catalog_images_cv/" in m["example_image"].replace("\\", "/") else "catalog_images"
            p = ROOT / "data/inventory_dataset" / folder / basename
            if p.is_file():
                if str(p) not in rec["images"]:
                    rec["images"].append(str(p))
            else:
                rec["warnings"].append(f"missing_reference:{basename}")
        if inventory_photos:
            rec["warnings"].append("location_photos_not_item_prototypes")
        elif not matches:
            rec["warnings"].append(f"unmapped_row:{item.row}")
    for rec in records.values():
        rec["prototype_source"] = "image+text" if rec["images"] else "text_only_missing_reference"
    return list(records.values())

def _normalize_location_token(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    m = re.search(r"(\d+)\s*[.\-_号柜层格/]+\s*(\d+)\s*[.\-_号柜层格/]+\s*(\d+)", text)
    if m:
        return f"{int(m.group(1))}.{int(m.group(2))}.{int(m.group(3))}"
    return text


def load_labeling_sheet(xlsx_path, crops_dir=None):
    """Load manually labeled single-item prototypes from labeling_sheet.xlsx.

    Blank category rows and rows whose 是否有效 is not '有效' are skipped cleanly
    so partial / in-progress annotation sheets can be used immediately and
    re-indexed automatically whenever the Excel file is updated.
    """
    import openpyxl

    xlsx = Path(xlsx_path)
    if not xlsx.is_file():
        raise FileNotFoundError(f"Labeling sheet not found: {xlsx}")
    crops_root = Path(crops_dir) if crops_dir else None

    wb = openpyxl.load_workbook(xlsx, data_only=True, read_only=True)
    try:
        ws = wb["待标注物品"] if "待标注物品" in wb.sheetnames else wb[wb.sheetnames[0]]
        row_iter = ws.iter_rows(values_only=True)
        raw_headers = next(row_iter, None)
        if not raw_headers:
            raise ValueError(f"Labeling sheet has no header row: {xlsx}")
        headers = [str(h).strip() if h is not None else "" for h in raw_headers]

        def find_col(*candidates):
            for cand in candidates:
                if cand in headers:
                    return headers.index(cand)
            for cand in candidates:
                for idx, h in enumerate(headers):
                    if cand in h:
                        return idx
            return None

        col_id = find_col("样本ID", "sample_id", "ID")
        col_loc = find_col("库位", "location")
        col_cat = find_col("类别名称(请填写)", "类别名称", "品名", "类别")
        col_spec = find_col("规格型号(选填)", "规格型号", "规格")
        col_valid = find_col("是否有效", "valid")
        col_crop = find_col("白底图路径", "crop_path")
        if col_cat is None:
            raise ValueError(f"Labeling sheet missing category column: {headers}")

        fallback_export = ROOT / "outputs" / "label_export_2026-11-18-1"
        samples = []
        total_rows = 0
        blank_rows = 0
        invalid_rows = 0
        missing_image_rows = 0

        for row in row_iter:
            if row is None or all(v is None or str(v).strip() == "" for v in row):
                continue
            total_rows += 1
            sample_id = str(row[col_id]).strip() if col_id is not None and col_id < len(row) and row[col_id] is not None else f"row_{total_rows}"
            location = _normalize_location_token(row[col_loc] if col_loc is not None and col_loc < len(row) else "")
            category = str(row[col_cat]).strip() if col_cat < len(row) and row[col_cat] is not None else ""
            spec = str(row[col_spec]).strip() if col_spec is not None and col_spec < len(row) and row[col_spec] is not None else ""
            valid_val = str(row[col_valid]).strip() if col_valid is not None and col_valid < len(row) and row[col_valid] is not None else "有效"
            crop_rel = str(row[col_crop]).strip() if col_crop is not None and col_crop < len(row) and row[col_crop] is not None else ""

            if valid_val and valid_val not in {"有效", "valid", "1", "true", "True", "是"}:
                invalid_rows += 1
                continue
            if not category:
                blank_rows += 1
                continue

            basename = Path(crop_rel.replace("\\", "/")).name if crop_rel else f"{sample_id}.png"
            candidate_paths = []
            if crops_root is not None:
                candidate_paths.append(crops_root / basename)
                if crop_rel:
                    candidate_paths.append(crops_root / crop_rel)
            if crop_rel:
                p_rel = Path(crop_rel)
                if p_rel.is_absolute():
                    candidate_paths.append(p_rel)
                else:
                    candidate_paths.append(xlsx.parent / crop_rel)
                    candidate_paths.append(fallback_export / crop_rel)
            candidate_paths.append(ROOT / "data" / "label_crops_white" / basename)
            candidate_paths.append(fallback_export / "crops_white" / basename)

            img_path = next((p for p in candidate_paths if p.is_file()), None)
            if img_path is None:
                missing_image_rows += 1
                continue

            samples.append({
                "sample_id": sample_id,
                "location": location,
                "name": category,
                "spec": spec,
                "image_path": str(img_path.resolve()),
            })
    finally:
        wb.close()

    category_names = sorted({s["name"] for s in samples})
    return {
        "xlsx_path": str(xlsx.resolve()),
        "crops_dir": str(crops_root.resolve()) if crops_root and crops_root.exists() else "",
        "samples": samples,
        "stats": {
            "total_rows": total_rows,
            "valid_labeled_rows": len(samples),
            "blank_rows": blank_rows,
            "invalid_rows": invalid_rows,
            "missing_image_rows": missing_image_rows,
            "category_count": len(category_names),
        },
    }


class LabelPrototypeIndex:
    """Multi-sample KNN + centroid prototype matcher with optional same-location boost."""

    def __init__(self, samples, sample_vectors):
        if not samples:
            raise ValueError("LabelPrototypeIndex requires at least one labeled sample")
        vecs = np.asarray(sample_vectors, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(samples):
            raise ValueError(f"sample_vectors shape mismatch: {vecs.shape} vs {len(samples)} samples")
        self.samples = list(samples)
        self.sample_vectors = normalize(vecs).astype(np.float32)

        by_cat: dict[str, list[int]] = {}
        for idx, s in enumerate(self.samples):
            by_cat.setdefault(s["name"], []).append(idx)

        self.categories = sorted(by_cat.keys())
        self.cat_sample_indices = [np.asarray(by_cat[c], dtype=np.int64) for c in self.categories]
        centroids = []
        self.cat_locations = []
        self.cat_specs = []
        for idx_arr in self.cat_sample_indices:
            centroids.append(normalize(self.sample_vectors[idx_arr].mean(axis=0)))
            locs = {self.samples[i]["location"] for i in idx_arr if self.samples[i].get("location")}
            self.cat_locations.append(locs)
            specs = [self.samples[i]["spec"] for i in idx_arr if self.samples[i].get("spec")]
            self.cat_specs.append(specs[0] if specs else "")
        self.cat_centroids = np.asarray(centroids, dtype=np.float32)

    def classify_vectors(
        self,
        query_vectors,
        *,
        location=None,
        location_boost: float = 0.05,
        low_conf_threshold: float = 0.75,
        top_k_samples: int = 3,
        top_n: int = 5,
        location_prior_mode: str = "local_first",
        foreign_local_max: float = 0.70,
        foreign_global_min: float = 0.92,
        foreign_margin_min: float = 0.12,
    ) -> list[dict]:
        q = np.asarray(query_vectors, dtype=np.float32)
        if q.size == 0:
            return []
        if q.ndim == 1:
            q = q[None, :]
        q = normalize(q).astype(np.float32)

        num_q = q.shape[0]
        num_c = len(self.categories)
        sim_samples = q @ self.sample_vectors.T  # (M, N)
        sim_centroids = q @ self.cat_centroids.T  # (M, C)

        norm_loc = _normalize_location_token(location)
        boost = float(location_boost) if location_boost else 0.0
        visual_scores = np.empty((num_q, num_c), dtype=np.float32)
        loc_bonuses = np.zeros((num_c,), dtype=np.float32)
        local_cat_indices = []
        best_sample_idx = np.empty((num_q, num_c), dtype=np.int64)

        for c_idx, s_indices in enumerate(self.cat_sample_indices):
            sub = sim_samples[:, s_indices]  # (M, n_c)
            n_c = sub.shape[1]
            k = min(max(1, int(top_k_samples)), n_c)
            if k == 1:
                best_pos = np.argmax(sub, axis=1)
                topk_mean = sub[np.arange(num_q), best_pos]
            elif k == n_c:
                best_pos = np.argmax(sub, axis=1)
                topk_mean = sub.mean(axis=1)
            else:
                part = np.partition(sub, n_c - k, axis=1)[:, n_c - k:]
                topk_mean = part.mean(axis=1)
                best_pos = np.argmax(sub, axis=1)
            best_sample_idx[:, c_idx] = s_indices[best_pos]
            visual_scores[:, c_idx] = 0.65 * topk_mean + 0.35 * sim_centroids[:, c_idx]
            if norm_loc and norm_loc in self.cat_locations[c_idx]:
                loc_bonuses[c_idx] = boost
                local_cat_indices.append(c_idx)

        final_scores = visual_scores + loc_bonuses[None, :]
        use_local_first = (location_prior_mode == "local_first") and bool(local_cat_indices)
        local_idx_arr = np.asarray(local_cat_indices, dtype=np.int64) if use_local_first else None
        results = []
        k_top = min(max(1, int(top_n)), num_c)
        for m in range(num_q):
            global_order = np.argsort(-final_scores[m])
            foreign_escape = False
            if use_local_first:
                local_vis = visual_scores[m, local_idx_arr]
                local_sorted = local_idx_arr[np.argsort(-local_vis)]
                best_local_c = int(local_sorted[0])
                best_local_vis = float(visual_scores[m, best_local_c])
                best_global_c = int(np.argmax(visual_scores[m]))
                best_global_vis = float(visual_scores[m, best_global_c])
                if (
                    norm_loc not in self.cat_locations[best_global_c]
                ) and (
                    best_local_vis < float(foreign_local_max)
                    and best_global_vis >= float(foreign_global_min)
                    and (best_global_vis - best_local_vis) >= float(foreign_margin_min)
                ):
                    foreign_escape = True
                    order = [best_global_c] + [int(c) for c in local_sorted if int(c) != best_global_c]
                else:
                    rest = [int(c) for c in global_order if int(c) not in set(local_cat_indices)]
                    order = [int(c) for c in local_sorted] + rest
                order = order[:k_top]
            else:
                order = [int(c) for c in global_order[:k_top]]

            top_list = []
            for c_i in order:
                top_list.append({
                    "name": self.categories[c_i],
                    "spec": self.cat_specs[c_i],
                    "score": round(float(final_scores[m, c_i]), 4),
                    "visual_score": round(float(visual_scores[m, c_i]), 4),
                    "fusion_score": round(float(final_scores[m, c_i]), 4),
                    "location_bonus": round(float(loc_bonuses[c_i]), 4),
                    "same_location": bool(loc_bonuses[c_i] > 0.0),
                    "sample_count": int(len(self.cat_sample_indices[c_i])),
                    "prototype_source": "label_sheet_image",
                })
            best = top_list[0]
            best_c = int(order[0])
            matched_sid = self.samples[int(best_sample_idx[m, best_c])]["sample_id"]
            low_conf = bool(best["visual_score"] < float(low_conf_threshold))
            results.append({
                "name": best["name"],
                "spec": best["spec"],
                "score": best["score"],
                "visual_score": best["visual_score"],
                "fusion_score": best["score"],
                "location_bonus": best["location_bonus"],
                "same_location": best["same_location"],
                "foreign_location_escape": foreign_escape,
                "low_confidence": low_conf,
                "matched_sample_id": matched_sid,
                "sample_count": best["sample_count"],
                "top5": top_list,
                "prototype_source": "label_sheet_image",
            })
        return results


def summarize_category_counts(
    items,
    *,
    name_key: str = "name",
    low_conf_key: str = "low_confidence",
    score_key: str = "visual_score",
) -> dict:
    grouped: dict[str, list[dict]] = {}
    low_total = 0
    for item in items:
        name = str(item.get(name_key) or "").strip() or "未分类"
        low = bool(item.get(low_conf_key, False))
        if low:
            low_total += 1
        grouped.setdefault(name, []).append(item)

    categories = []
    for name, grp in grouped.items():
        scores = [float(x.get(score_key, x.get("score", 0.0)) or 0.0) for x in grp]
        categories.append({
            "name": name,
            "count": len(grp),
            "low_confidence_count": sum(1 for x in grp if x.get(low_conf_key, False)),
            "avg_score": round(sum(scores) / max(1, len(scores)), 4),
            "min_score": round(min(scores), 4) if scores else 0.0,
        })
    categories.sort(key=lambda x: (-x["count"], x["name"]))
    return {
        "total_items": len(items),
        "category_count": len(categories),
        "low_confidence_total": low_total,
        "categories": categories,
    }


def diff_category_counts(before_summary: dict, after_summary: dict) -> list[dict]:
    b_map = {c["name"]: c for c in (before_summary or {}).get("categories", [])}
    a_map = {c["name"]: c for c in (after_summary or {}).get("categories", [])}
    all_names = sorted(set(b_map.keys()) | set(a_map.keys()))
    rows = []
    for name in all_names:
        bc = int(b_map[name]["count"]) if name in b_map else 0
        ac = int(a_map[name]["count"]) if name in a_map else 0
        rows.append({
            "name": name,
            "before_count": bc,
            "after_count": ac,
            "delta": ac - bc,
            "before_low_conf": int(b_map[name]["low_confidence_count"]) if name in b_map else 0,
            "after_low_conf": int(a_map[name]["low_confidence_count"]) if name in a_map else 0,
        })
    rows.sort(key=lambda r: (-abs(r["delta"]), -r["after_count"], -r["before_count"], r["name"]))
    return rows


class MobileCLIPClassifier:
    def __init__(self, model_dir, device="cuda", log=print):
        import open_clip
        self.log = log
        self.device = "cuda" if device != "cpu" and torch.cuda.is_available() else "cpu"
        self.path = Path(model_dir) / "mobileclip2_s4.pt"
        if not self.path.exists():
            raise FileNotFoundError(f"Download apple/MobileCLIP2-S4 to {model_dir}")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms("MobileCLIP2-S4", pretrained=str(self.path), device=self.device)
        from torchvision.transforms import Compose
        # Applied identically to reference images and query crops. Its repr is
        # part of the cache fingerprint, invalidating old center-cropped vectors.
        self.preprocess = Compose([WhiteSquarePad(), self.preprocess])
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer("MobileCLIP2-S4")
        self.cache_hit = False
        self.label_index = None
        self.label_audit = None

    def to_device(self, device: str) -> "MobileCLIPClassifier":
        target = "cuda" if device != "cpu" and torch.cuda.is_available() else "cpu"
        if self.device != target:
            self.model.to(target)
            self.device = target
            if target == "cpu" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def image_vector(self, path):
        return self.image_vectors([path],batch_size=1)[0]

    @torch.inference_mode()
    def image_vectors(self, paths, batch_size=4):
        """Encode in bounded microbatches, preserving order and backing off on CUDA OOM."""
        paths=list(paths)
        if not paths: return np.empty((0,0),dtype=np.float32)
        if not isinstance(batch_size,int) or not 1 <= batch_size <= 32:
            raise ValueError('图像批大小必须为 1 至 32')
        result=[];offset=0;current=batch_size;used=[]
        while offset < len(paths):
            chunk=paths[offset:offset+current]
            tensors=[]; x=None
            try:
                for path in chunk:
                    with Image.open(path) as image:
                        tensors.append(self.preprocess(image.convert('RGB')))
                x=torch.stack(tensors).to(self.device)
                with torch.autocast(self.device,enabled=self.device=='cuda'):
                    encoded=self.model.encode_image(x).float().cpu().numpy()
                result.append(normalize(encoded)); used.append(len(chunk));offset+=len(chunk)
            except torch.cuda.OutOfMemoryError:
                if current<=1: raise
                current=max(1,current//2)
                self.log(f'MobileCLIP 显存不足，批大小降为 {current} 后重试')
                if x is not None: del x
                if self.device=='cuda': torch.cuda.empty_cache()
            finally:
                tensors.clear()
        self.last_batch_sizes=used
        return np.concatenate(result,axis=0)

    @torch.inference_mode()
    def text_vector(self, texts):
        tokens = self.tokenizer(texts).to(self.device)
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            x = normalize(self.model.encode_text(tokens).float().cpu().numpy())
        return normalize(x.mean(axis=0))

    def prepare(self, catalog, cache_dir, force=False):
        self.records = prototype_records(catalog)
        metadata = {"revision": MODEL_REVISION, "source": "https://huggingface.co/apple/MobileCLIP2-S4", "dependencies": {p: importlib.metadata.version(p) for p in ("open_clip_torch", "timm", "torch")}, "weights_sha256": digest(self.path), "preprocess": str(self.preprocess), "records": self.records, "reference_hashes": {p: digest(p) for r in self.records for p in r["images"]}}
        fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"{fingerprint}.npz"
        self.cache_hit = cache.exists() and not force
        if self.cache_hit:
            with np.load(cache, allow_pickle=False) as data:
                self.iv, self.tv, self.has_image = data["images"], data["texts"], data["has_image"]
        else:
            iv, tv, hi = [], [], []
            for n, rec in enumerate(self.records):
                t = self.text_vector(rec["texts"])
                images = [self.image_vector(p) for p in rec["images"]]
                iv.append(normalize(np.mean(images, axis=0)) if images else np.zeros_like(t))
                tv.append(t)
                hi.append(bool(images))
                if n % 20 == 0:
                    self.log(f"MobileCLIP prototypes {n+1}/{len(self.records)}")
            self.iv, self.tv, self.has_image = np.asarray(iv), np.asarray(tv), np.asarray(hi)
            np.savez_compressed(cache, images=self.iv, texts=self.tv, has_image=self.has_image)
        self.audit = {"fingerprint": fingerprint, "cache_hit": self.cache_hit, "count": len(self.records), "missing_images": int((~self.has_image).sum()), **metadata}
        (cache_dir / "audit.json").write_text(json.dumps(self.audit, ensure_ascii=False, indent=2), encoding="utf-8")
        return {**{k: self.audit[k] for k in ("fingerprint", "cache_hit", "count", "missing_images")},
                "unvalidated_chinese_text": sum(any(w.startswith("chinese_text_unvalidated:") for w in r.get("warnings", [])) for r in self.records),
                "location_photos_excluded": any("location_photos_not_item_prototypes" in r.get("warnings", []) for r in self.records)}

    def rank(self, path, alpha=.5, allowed_keys=None):
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("fusion alpha must be between 0 and 1")
        allowed = None if allowed_keys is None else set(allowed_keys)
        mask = np.array([allowed is None or (record["name"], record["spec"]) in allowed
                         for record in self.records], dtype=bool)
        if not np.any(mask):
            return {"fusion": [], "image": [], "text": []}
        q = self.image_vector(path)
        fused = normalize(alpha * self.iv + (1-alpha) * self.tv)
        fused[~self.has_image] = self.tv[~self.has_image]
        si, st, sf = self.iv @ q, self.tv @ q, fused @ q
        def top(scores):
            scores = np.where(mask, scores, -np.inf)
            return [{"name": self.records[i]["name"], "spec": self.records[i]["spec"], "prototype_source": self.records[i]["prototype_source"], "warnings": self.records[i].get("warnings", []), "image_score": float(si[i]) if self.has_image[i] else None, "text_score": float(st[i]), "fusion_score": float(sf[i])} for i in np.argsort(-scores)[:5] if np.isfinite(scores[i])]
        return {"fusion": top(sf), "image": top(np.where(self.has_image, si, -np.inf)), "text": top(st)}

    def prepare_from_label_sheet(self, xlsx_path, crops_dir, cache_dir, force=False, batch_size=16):
        """Build or load cached MobileCLIP2 sample prototypes from labeling_sheet.xlsx.

        Automatically invalidates both in-memory and disk cache whenever labeling_sheet.xlsx changes.
        """
        xlsx_resolved = str(Path(xlsx_path).resolve())
        xlsx_st = Path(xlsx_resolved).stat()
        crops_resolved = str(Path(crops_dir).resolve()) if crops_dir and Path(crops_dir).exists() else ""
        weights_sig = digest(self.path)
        mem_key = (xlsx_resolved, xlsx_st.st_size, xlsx_st.st_mtime_ns, crops_resolved, weights_sig, str(self.preprocess))
        if not force and mem_key in _LABEL_INDEX_MEM_CACHE:
            idx_obj, audit_obj = _LABEL_INDEX_MEM_CACHE[mem_key]
            self.label_index = idx_obj
            self.cache_hit = True
            self.label_audit = {**audit_obj, "cache_hit": True, "memory_cache_hit": True}
            self.log(
                f"MobileCLIP2 label-sheet memory cache hit: {audit_obj['valid_labeled_rows']} samples, "
                f"{audit_obj['category_count']} categories"
            )
            return dict(self.label_audit)

        loaded = load_labeling_sheet(xlsx_path, crops_dir)
        samples = loaded["samples"]
        if not samples:
            raise ValueError(f"No valid labeled samples found in {xlsx_path} (stats={loaded['stats']})")
        xlsx_sha = digest(loaded["xlsx_path"])
        sample_sig = []
        for s in samples:
            st = Path(s["image_path"]).stat()
            sample_sig.append([s["sample_id"], s["location"], s["name"], s["spec"], st.st_size, st.st_mtime_ns])
        metadata = {
            "kind": "label_sheet_v1",
            "revision": MODEL_REVISION,
            "weights_sha256": weights_sig,
            "preprocess": str(self.preprocess),
            "xlsx_sha256": xlsx_sha,
            "sample_sig": sample_sig,
        }
        fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"label_sheet_{fingerprint}.npz"
        self.cache_hit = cache_path.exists() and not force
        if self.cache_hit:
            with np.load(cache_path, allow_pickle=False) as data:
                sample_vectors = data["sample_vectors"].astype(np.float32)
            self.log(
                f"MobileCLIP2 label-sheet cache hit: {loaded['stats']['valid_labeled_rows']} samples, "
                f"{loaded['stats']['category_count']} categories"
            )
        else:
            self.log(
                f"Building MobileCLIP2 label-sheet prototypes: {loaded['stats']['valid_labeled_rows']} samples, "
                f"{loaded['stats']['category_count']} categories (skipped {loaded['stats']['blank_rows']} blank)"
            )
            paths = [s["image_path"] for s in samples]
            sample_vectors = self.image_vectors(paths, batch_size=min(32, max(1, int(batch_size)))).astype(np.float32)
            np.savez_compressed(cache_path, sample_vectors=sample_vectors)
        self.label_index = LabelPrototypeIndex(samples, sample_vectors)
        self.label_audit = {
            "fingerprint": fingerprint,
            "cache_hit": self.cache_hit,
            "xlsx_path": loaded["xlsx_path"],
            "crops_dir": loaded["crops_dir"],
            **loaded["stats"],
        }
        _LABEL_INDEX_MEM_CACHE.clear()
        _LABEL_INDEX_MEM_CACHE[mem_key] = (self.label_index, dict(self.label_audit))
        (cache_dir / "label_sheet_audit.json").write_text(
            json.dumps(self.label_audit, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return dict(self.label_audit)

    def classify_with_label_sheet(
        self,
        query_vectors,
        *,
        location=None,
        location_boost: float = 0.05,
        low_conf_threshold: float = 0.72,
        top_k_samples: int = 3,
        top_n: int = 5,
    ):
        if self.label_index is None:
            raise RuntimeError("Call prepare_from_label_sheet() before classify_with_label_sheet()")
        return self.label_index.classify_vectors(
            query_vectors,
            location=location,
            location_boost=location_boost,
            low_conf_threshold=low_conf_threshold,
            top_k_samples=top_k_samples,
            top_n=top_n,
        )


def classify_mobileclip_candidates(args, catalog, candidates):
    from run_text_prompt_count import clear_cuda
    log = getattr(args, "log_callback", print)
    label_sheet = getattr(args, "label_sheet_xlsx", None)
    label_crops_dir = getattr(args, "label_crops_dir", None)
    use_label_sheet = bool(label_sheet and Path(label_sheet).is_file())

    engine = acquire_resident_mobileclip(args.mobileclip_model_dir, args.device, log)
    try:
        if use_label_sheet:
            audit = engine.prepare_from_label_sheet(label_sheet, label_crops_dir, args.mobileclip_cache_dir)
            location = _normalize_location_token(getattr(args, "location_hint", ""))
            if not location and candidates:
                try:
                    from depth_roi import infer_location_and_layer
                    inferred, _ = infer_location_and_layer(candidates[0].image_path)
                    location = _normalize_location_token(inferred)
                except Exception:
                    location = ""
            location_boost = float(getattr(args, "mobileclip_location_boost", 0.05))
            low_conf_threshold = float(getattr(args, "mobileclip_low_conf_threshold", 0.72))

            valid_cands = []
            for cand in candidates:
                if not cand.crop_path:
                    cand.qwen_decision = {
                        "is_valid_instance": False,
                        "needs_review": True,
                        "low_confidence": True,
                        "reason": cand.asset_error or "missing_crop",
                        "classifier_type": "mobileclip2_label_sheet",
                    }
                else:
                    valid_cands.append(cand)
            if valid_cands:
                q_vecs = engine.image_vectors([c.crop_path for c in valid_cands], batch_size=8)
                preds = engine.classify_with_label_sheet(
                    q_vecs,
                    location=location,
                    location_boost=location_boost,
                    low_conf_threshold=low_conf_threshold,
                )
                for cand, pred in zip(valid_cands, preds):
                    loc_note = f"，同库位 +{pred['location_bonus']:.2f}" if pred["same_location"] else ""
                    if pred["low_confidence"]:
                        reason = (
                            f"低置信度（视觉相似度 {pred['visual_score']:.2f} < {low_conf_threshold:.2f}{loc_note}），"
                            f"已归入 Top-1「{pred['name']}」，建议人工复核"
                        )
                    else:
                        reason = f"标注库匹配成功（视觉相似度 {pred['visual_score']:.2f}{loc_note}，样本 {pred['matched_sample_id']}）"
                    cand.qwen_decision = {
                        **pred,
                        "classifier_type": "mobileclip2_label_sheet",
                        "is_valid_instance": True,
                        "needs_review": pred["low_confidence"],
                        "name_confidence": pred["visual_score"],
                        "spec_confidence": 0.0,
                        "status": "low_confidence" if pred["low_confidence"] else "confirmed",
                        "reason": reason,
                        "spec_reason": "",
                        "label_sheet_audit": audit,
                    }
            return

        engine.prepare(catalog, args.mobileclip_cache_dir)
        for cand in candidates:
            if not cand.crop_path:
                cand.qwen_decision = {"is_valid_instance": False, "needs_review": True, "reason": cand.asset_error or "missing_crop", "classifier_type": "mobileclip2"}
                continue
            result = engine.rank(cand.crop_path, args.mobileclip_alpha)["fusion"]
            best = result[0]
            reason = "图文相似度检索未校准；名称及规格均需确认"
            if any(w.startswith("chinese_text_unvalidated:") for w in best.get("warnings", [])):
                reason += "；类别使用未经校准的中文文本"
            if best.get("prototype_source") == "text_only_missing_reference":
                reason += "；缺少单品参考图"
            cand.qwen_decision = {**best, "top5": result, "classifier_type": "mobileclip2", "is_valid_instance": True, "needs_review": True, "name_confidence": 0., "spec_confidence": 0., "status": "name_review_required", "reason": reason, "spec_reason": "规格候选非可见尺寸/型号确认"}
    finally:
        release_resident_mobileclip(engine)
        clear_cuda()
