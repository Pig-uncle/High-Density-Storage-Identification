"""Batch-export SAM3 segmented item crops + Excel labeling workbook for dataset creation.

Outputs a self-contained folder (and optional .zip) that is both easy for humans to label
and directly ingestible into MobileCLIP2 prototype classification later:
  - labeling_sheet.xlsx : Embedded thumbnails + catalog reference items + fillable label columns
  - overlays/           : Full shelf images with numbered boxes (#01, #02, ...)
  - crops_white/        : White-background masked crops (matches MobileCLIP2 input format)
  - crops_raw/          : Raw bbox crops with shelf context (helps human recognition)
  - manifest.json       : Machine-readable metadata for downstream prototype building
  - 标注说明.txt         : Short instructions for labelers
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "code" / "inventory_reasoning_app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from run_text_prompt_count import (  # noqa: E402
    Candidate,
    build_text_catalog,
    collect_sam3_candidates,
    read_image,
    white_background_crop,
    write_image,
)

PALETTE = [
    (46, 204, 113),
    (52, 152, 219),
    (231, 76, 60),
    (241, 196, 15),
    (155, 89, 182),
    (230, 126, 34),
    (26, 188, 156),
    (236, 112, 99),
]


def natural_location_key(path: Path) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", path.stem)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def discover_rgb_images(input_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    images: list[Path] = []
    for p in input_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        stem_low = p.stem.lower()
        if stem_low.endswith("_depth") or "depth" in stem_low:
            continue
        images.append(p)
    images.sort(key=natural_location_key)
    return images


def extract_location(image_path: Path) -> str:
    m = re.search(r"(\d+\.\d+\.\d+)", image_path.stem)
    if m:
        return m.group(1)
    m2 = re.search(r"shelf_(\d+)_(\d+)_(\d+)", image_path.stem, re.IGNORECASE)
    if m2:
        return f"{m2.group(1)}.{m2.group(2)}.{m2.group(3)}"
    return image_path.stem


def load_webui_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def build_sam_args(cfg: dict[str, Any], output_dir: Path) -> SimpleNamespace:
    sam_dir = Path(cfg.get("sam3_model_dir") or "models/sam3/facebook_sam3")
    if not sam_dir.is_absolute():
        sam_dir = (ROOT / sam_dir).resolve()
    return SimpleNamespace(
        sam3_model_dir=sam_dir,
        sam3_prompts=str(cfg.get("sam3_prompts") or "equipment,package"),
        sam3_threshold=float(cfg.get("sam3_threshold", 0.15)),
        sam3_mask_threshold=float(cfg.get("sam3_mask_threshold", 0.5)),
        sam3_long_side=int(cfg.get("sam3_long_side", 1600)),
        min_area_ratio=float(cfg.get("min_area_ratio", 0.002)),
        max_area_ratio=float(cfg.get("max_area_ratio", 0.85)),
        dedupe_iou=float(cfg.get("dedupe_iou", 0.8)),
        dedupe_containment=float(cfg.get("dedupe_containment", 0.98)),
        max_candidates=int(cfg.get("max_candidates", 0)),
        device=str(cfg.get("device") or "cuda"),
        use_depth_roi=bool(cfg.get("use_depth_roi", True)),
        output_dir=output_dir,
        log_callback=lambda msg: print(f"[export] {msg}", flush=True),
    )


def load_catalog_lookup(catalog_path: Path | None, sheet_name: str) -> tuple[dict[str, list[str]], list[dict[str, str]]]:
    loc_map: dict[str, list[str]] = defaultdict(list)
    vocab_rows: list[dict[str, str]] = []
    if catalog_path is None or not catalog_path.exists():
        return loc_map, vocab_rows
    try:
        catalog = build_text_catalog(catalog_path, sheet_name)
    except Exception as exc:
        print(f"[export] Warning: failed to load catalog {catalog_path}: {exc!r}", flush=True)
        return loc_map, vocab_rows
    seen_vocab: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item in catalog.items:
        name = (item.name or "").strip()
        spec = (item.spec or "").strip()
        loc = (item.location or "").strip()
        if not name:
            continue
        label = f"{name}({spec})" if spec else name
        if loc and label not in loc_map[loc]:
            loc_map[loc].append(label)
        if loc and loc not in seen_vocab[(name, spec)]:
            seen_vocab[(name, spec)].append(loc)
        elif not loc:
            seen_vocab.setdefault((name, spec), [])
    for (name, spec), locs in sorted(seen_vocab.items()):
        vocab_rows.append({"name": name, "spec": spec, "locations": ", ".join(locs)})
    return loc_map, vocab_rows


def draw_numbered_overlay(image_bgr: np.ndarray, candidates: list[Candidate], out_path: Path) -> None:
    canvas = image_bgr.copy()
    mask_layer = image_bgr.copy()
    for idx, cand in enumerate(candidates, start=1):
        color = PALETTE[(idx - 1) % len(PALETTE)]
        if cand.mask is not None and cand.mask.shape[:2] == canvas.shape[:2]:
            mask_layer[cand.mask > 0] = color
    canvas = cv2.addWeighted(canvas, 0.72, mask_layer, 0.28, 0)
    for idx, cand in enumerate(candidates, start=1):
        color = PALETTE[(idx - 1) % len(PALETTE)]
        x1, y1, x2, y2 = cand.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"#{idx:02d}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
        cv2.putText(canvas, tag, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if ok:
        out_path.write_bytes(buf.tobytes())


def make_thumbnail_png_bytes(img_path: Path, max_side: int = 108) -> bytes:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def build_labeling_workbook(
    rows: list[dict[str, Any]],
    vocab_rows: list[dict[str, str]],
    output_dir: Path,
    xlsx_path: Path,
) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "待标注物品"

    headers = [
        "样本ID",
        "库位",
        "框号",
        "白底抠图(预览)",
        "原图裁切(预览)",
        "台账该库位参考物资",
        "类别名称(请填写)",
        "规格型号(选填)",
        "是否有效",
        "备注",
        "分割置信度",
        "面积占比",
        "白底图路径",
        "原裁切路径",
        "总览图路径",
    ]
    ws.append(headers)

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
    editable_fill = PatternFill("solid", fgColor="FFF9DB")
    body_font = Font(name="Microsoft YaHei", size=10)
    thin = Side(style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[1].height = 28

    col_widths = {
        1: 16,
        2: 10,
        3: 8,
        4: 18,
        5: 18,
        6: 34,
        7: 22,
        8: 18,
        9: 14,
        10: 20,
        11: 12,
        12: 11,
        13: 30,
        14: 30,
        15: 28,
    }
    for col_idx, width in col_widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    for idx, item in enumerate(rows, start=2):
        ws.cell(row=idx, column=1, value=item["sample_id"])
        ws.cell(row=idx, column=2, value=item["location"])
        ws.cell(row=idx, column=3, value=f"#{item['box_index']:02d}")
        ws.cell(row=idx, column=6, value=item["catalog_hint"])
        ws.cell(row=idx, column=7, value="")
        ws.cell(row=idx, column=8, value="")
        ws.cell(row=idx, column=9, value="有效")
        ws.cell(row=idx, column=10, value="")
        ws.cell(row=idx, column=11, value=round(float(item["score"]), 3))
        ws.cell(row=idx, column=12, value=round(float(item["area_ratio"]), 4))
        ws.cell(row=idx, column=13, value=item["crop_white"])
        ws.cell(row=idx, column=14, value=item["crop_raw"])
        ws.cell(row=idx, column=15, value=item["overlay"])

        ws.row_dimensions[idx].height = 88
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=idx, column=col_idx)
            c.font = body_font
            c.border = border
            c.alignment = Alignment(
                horizontal="center" if col_idx in (1, 2, 3, 9, 11, 12) else "left",
                vertical="center",
                wrap_text=True,
            )
            if col_idx in (7, 8, 9, 10):
                c.fill = editable_fill

        white_abs = output_dir / item["crop_white"]
        raw_abs = output_dir / item["crop_raw"]
        if white_abs.exists():
            xl_img = XLImage(io.BytesIO(make_thumbnail_png_bytes(white_abs, max_side=108)))
            ws.add_image(xl_img, f"D{idx}")
        if raw_abs.exists():
            xl_img2 = XLImage(io.BytesIO(make_thumbnail_png_bytes(raw_abs, max_side=108)))
            ws.add_image(xl_img2, f"E{idx}")

    if rows:
        dv = DataValidation(type="list", formula1='"有效,误检,残缺/遮挡,背景/非物资"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"I2:I{len(rows) + 1}")

    ws.freeze_panes = "D2"

    # Sheet 2: standard category vocabulary
    ws2 = wb.create_sheet("类别词表(参考)")
    ws2.append(["标准类别名称", "台账规格型号", "台账所在库位"])
    for col_idx in range(1, 4):
        c = ws2.cell(row=1, column=col_idx)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center", vertical="center")
    ws2.column_dimensions["A"].width = 28
    ws2.column_dimensions["B"].width = 28
    ws2.column_dimensions["C"].width = 30
    for r in vocab_rows:
        ws2.append([r["name"], r["spec"], r["locations"]])
    ws2.freeze_panes = "A2"

    wb.save(xlsx_path)


def write_labeler_guide(output_dir: Path, image_count: int, crop_count: int) -> None:
    guide = f"""密集库分割物品人工打标说明
====================================
本目录共包含 {image_count} 个库位、{crop_count} 个自动分割出的候选物品图。

1. 怎么标注（只需改一个文件）：
   打开 labeling_sheet.xlsx，在【待标注物品】页填写黄色底色的列：
   - 【类别名称(请填写)】：请优先从【台账该库位参考物资】或第二个工作表【类别词表(参考)】中复制标准名称，保持同一类物品名称完全一致。
   - 【规格型号(选填)】：肉眼可确认规格时填写，不确定可留空。
   - 【是否有效】：下拉选择：
       * 有效       ：是一个完整可辨认的实物物品
       * 误检       ：货架边、标签纸、阴影、空位等非物品
       * 残缺/遮挡  ：被严重截断或挡住，不适合做标准参考图
       * 背景/非物资：其他无关物体

2. 看图技巧：
   - 表格里已内嵌【白底抠图】和【原图裁切】缩略图；
   - 如果单看小图不确定是什么，可以打开 overlays/ 里对应库位的总览图，按【框号】(#01, #02...) 对照整张货架图确认；
   - crops_white/ 和 crops_raw/ 分别是高清白底图和高清原裁切图，文件名与【样本ID】一致。

3. 标完后：
   保存 labeling_sheet.xlsx（不要改动样本ID和文件名），把表格或整个文件夹发回即可，系统会自动按类别建立相似度参考库。
"""
    (output_dir / "标注说明.txt").write_text(guide, encoding="utf-8")


def zip_directory(folder: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                arcname = f"{folder.name}/{p.relative_to(folder).as_posix()}"
                zf.write(p, arcname)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "test" / "2026-11-18-1_相机")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "label_export_2026-11-18-1")
    parser.add_argument("--config", type=Path, default=APP_DIR / "webui_config.json")
    parser.add_argument("--catalog", type=Path, default=None)
    parser.add_argument("--sheet", type=str, default=None)
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 张图（0 表示全部）")
    parser.add_argument("--zip", action="store_true", help="导出后打包为同目录 .zip 文件")
    args_cli = parser.parse_args()

    t0 = time.time()
    input_dir = args_cli.input_dir.resolve()
    output_dir = args_cli.output_dir.resolve()
    cfg = load_webui_config(args_cli.config.resolve())

    images = discover_rgb_images(input_dir)
    if args_cli.limit > 0:
        images = images[: args_cli.limit]
    if not images:
        raise FileNotFoundError(f"No RGB images found under {input_dir}")

    print(f"[export] Input: {input_dir} ({len(images)} RGB images)", flush=True)
    print(f"[export] Output: {output_dir}", flush=True)

    catalog_path = args_cli.catalog
    if catalog_path is None and cfg.get("catalog_xlsx"):
        cand_cat = Path(cfg["catalog_xlsx"])
        catalog_path = cand_cat if cand_cat.is_absolute() else (ROOT / cand_cat)
    sheet_name = args_cli.sheet or str(cfg.get("sheet_name") or "Sheet2")
    loc_hints, vocab_rows = load_catalog_lookup(catalog_path, sheet_name)
    print(f"[export] Catalog hints loaded: {len(loc_hints)} locations, {len(vocab_rows)} vocab items", flush=True)

    (output_dir / "crops_white").mkdir(parents=True, exist_ok=True)
    (output_dir / "crops_raw").mkdir(parents=True, exist_ok=True)
    (output_dir / "overlays").mkdir(parents=True, exist_ok=True)

    sam_args = build_sam_args(cfg, output_dir)
    candidates, stats = collect_sam3_candidates(sam_args, images)

    by_image: dict[Path, list[Candidate]] = defaultdict(list)
    for cand in candidates:
        by_image[cand.image_path].append(cand)

    manifest_rows: list[dict[str, Any]] = []
    for img_path in images:
        loc = extract_location(img_path)
        img_cands = sorted(
            by_image.get(img_path, []),
            key=lambda c: (c.bbox[0], c.bbox[1]),
        )
        image_bgr = read_image(img_path)
        overlay_rel = f"overlays/{loc}_overlay.jpg"
        draw_numbered_overlay(image_bgr, img_cands, output_dir / overlay_rel)

        hint_text = "；".join(loc_hints.get(loc, []))
        for box_idx, cand in enumerate(img_cands, start=1):
            try:
                white_crop, raw_crop = white_background_crop(image_bgr, cand.mask, cand.bbox)
            except ValueError:
                continue
            sample_id = f"{loc}_{box_idx:02d}"
            white_rel = f"crops_white/{sample_id}.png"
            raw_rel = f"crops_raw/{sample_id}.png"
            write_image(output_dir / white_rel, white_crop)
            write_image(output_dir / raw_rel, raw_crop)
            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "location": loc,
                    "box_index": box_idx,
                    "source_image": img_path.name,
                    "bbox": list(cand.bbox),
                    "score": float(cand.sam3_score),
                    "prompt": cand.prompt,
                    "area_ratio": float(cand.area_ratio),
                    "catalog_hint": hint_text,
                    "crop_white": white_rel,
                    "crop_raw": raw_rel,
                    "overlay": overlay_rel,
                    "label": "",
                    "spec": "",
                    "validity": "有效",
                }
            )

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_dir": str(input_dir),
        "images_processed": len(images),
        "total_crops": len(manifest_rows),
        "sam_stats": stats,
        "items": manifest_rows,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    build_labeling_workbook(manifest_rows, vocab_rows, output_dir, output_dir / "labeling_sheet.xlsx")
    write_labeler_guide(output_dir, len(images), len(manifest_rows))

    summary = {
        "output_dir": str(output_dir),
        "images_processed": len(images),
        "total_crops": len(manifest_rows),
        "seconds": round(time.time() - t0, 2),
    }
    if args_cli.zip:
        zip_path = output_dir.parent / f"{output_dir.name}.zip"
        zip_directory(output_dir, zip_path)
        summary["zip_path"] = str(zip_path)
        summary["zip_mb"] = round(zip_path.stat().st_size / (1024 * 1024), 2)

    print("[export] DONE:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
