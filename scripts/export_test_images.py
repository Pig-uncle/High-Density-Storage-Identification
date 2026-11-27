"""Export embedded Sheet2 warehouse photos by their verified location.

This exporter never deletes or overwrites files. It follows the Excel rich-image
relationships, checks that each image has one unambiguous location, and preserves
the original bytes and extension.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/inventory_reasoning_app"))
from run_text_prompt_count import build_text_catalog

WORKBOOK = ROOT / "data/密集库1-8库.xlsx"


def export(dest: Path, dry_run: bool) -> dict:
    catalog = build_text_catalog(WORKBOOK, "Sheet2")
    planned = []
    counts = {}
    with ZipFile(WORKBOOK) as archive:
        for cell, member in sorted(catalog.image_map.items(), key=lambda x: int(x[0][1:])):
            locations = {item.location for item in catalog.items if cell in item.photo_cells and item.location}
            if len(locations) != 1:
                raise ValueError(f"图片 {cell} 未能唯一映射到库位: {locations}")
            location = next(iter(locations))
            if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){2,}", location):
                raise ValueError(f"库位格式不安全: {location!r}")
            data = archive.read(member)
            with Image.open(io.BytesIO(data)) as img:
                fmt = img.format
                img.verify()
            suffix = {"JPEG": ".jpeg", "PNG": ".png"}.get(fmt)
            if suffix is None:
                raise ValueError(f"不支持的图片格式: {fmt}")
            counts[location] = counts.get(location, 0) + 1
            prefix = location if counts[location] == 1 else f"{location}_{counts[location]:02d}"
            filename = prefix + suffix
            path = dest / filename
            if path.exists():
                raise FileExistsError(f"不会覆盖已有文件: {path}")
            planned.append({"cell": cell, "location": location, "file": filename,
                            "sha256": hashlib.sha256(data).hexdigest(), "data": data})
    if len({entry["file"].casefold() for entry in planned}) != len(planned):
        raise ValueError("生成文件名发生冲突")
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        for entry in planned:
            with (dest / entry["file"]).open("xb") as file:
                file.write(entry["data"])
        for entry in planned:
            actual = hashlib.sha256((dest / entry["file"]).read_bytes()).hexdigest()
            if actual != entry["sha256"]:
                raise IOError(f"导出校验失败: {entry['file']}")
    missing = sorted({item.location for item in catalog.items if item.location} - set(counts))
    return {"dry_run": dry_run, "photos": len(planned), "locations_with_photos": len(counts),
            "locations_without_photos": missing,
            "entries": [{k: v for k, v in row.items() if k != "data"} for row in planned]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "test")
    parser.add_argument("--execute", action="store_true", help="不加此参数时仅检查，不写文件")
    args = parser.parse_args()
    print(json.dumps(export(args.dest.resolve(), not args.execute), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
