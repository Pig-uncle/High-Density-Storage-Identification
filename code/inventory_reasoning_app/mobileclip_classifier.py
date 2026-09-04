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
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def prototype_records(catalog):
    mapping = json.loads((ROOT / "data/inventory_dataset/catalog_images_cv/catalog_cv.json").read_text(encoding="utf-8"))["items"]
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
            raise ValueError(f"Missing offline English name: {item.name}")
        evidence = item.spec + " " + item.description
        attrs = [v for k, v in ATTRIBUTES.items() if k in evidence]
        texts = [f"a photo of a {name}", f"a {name}. " + ", ".join(attrs[:8])]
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
        if not matches:
            rec["warnings"].append(f"unmapped_row:{item.row}")
    for rec in records.values():
        rec["prototype_source"] = "image+text" if rec["images"] else "text_only_missing_reference"
    return list(records.values())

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

    @torch.inference_mode()
    def image_vector(self, path):
        with Image.open(path) as image:
            x = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            return normalize(self.model.encode_image(x).float().cpu().numpy())[0]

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
        return {k: self.audit[k] for k in ("fingerprint", "cache_hit", "count", "missing_images")}

    def rank(self, path, alpha=.5):
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("fusion alpha must be between 0 and 1")
        q = self.image_vector(path)
        fused = normalize(alpha * self.iv + (1-alpha) * self.tv)
        fused[~self.has_image] = self.tv[~self.has_image]
        si, st, sf = self.iv @ q, self.tv @ q, fused @ q
        def top(scores):
            return [{"name": self.records[i]["name"], "spec": self.records[i]["spec"], "prototype_source": self.records[i]["prototype_source"], "image_score": float(si[i]) if self.has_image[i] else None, "text_score": float(st[i]), "fusion_score": float(sf[i])} for i in np.argsort(-scores)[:5] if np.isfinite(scores[i])]
        return {"fusion": top(sf), "image": top(np.where(self.has_image, si, -np.inf)), "text": top(st)}

def classify_mobileclip_candidates(args, catalog, candidates):
    from run_text_prompt_count import clear_cuda
    engine = MobileCLIPClassifier(args.mobileclip_model_dir, args.device, getattr(args, "log_callback", print))
    try:
        engine.prepare(catalog, args.mobileclip_cache_dir)
        for cand in candidates:
            if not cand.crop_path:
                cand.qwen_decision = {"is_valid_instance": False, "needs_review": True, "reason": cand.asset_error or "missing_crop", "classifier_type": "mobileclip2"}
                continue
            result = engine.rank(cand.crop_path, args.mobileclip_alpha)["fusion"]
            best = result[0]
            cand.qwen_decision = {**best, "top5": result, "classifier_type": "mobileclip2", "is_valid_instance": True, "needs_review": True, "name_confidence": 0., "spec_confidence": 0., "status": "name_review_required", "reason": "图文相似度检索未校准；名称及规格均需确认", "spec_reason": "规格候选非可见尺寸/型号确认"}
    finally:
        del engine
        clear_cuda()
