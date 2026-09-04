from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from .specs import normalize_spec_tokens


@dataclass(frozen=True)
class InventoryItem:
    item_id: str
    row: int
    shelf_partition: str
    shelf_level: str
    shelf_cell: str
    item_type: str
    name: str
    spec: str
    spec_tokens: list[str]
    example_image: str | None


class InventoryCatalog:
    def __init__(self, items: list[InventoryItem]) -> None:
        self.items = items
        self.by_name: dict[str, list[InventoryItem]] = {}
        for item in items:
            self.by_name.setdefault(item.name, []).append(item)

    @property
    def names(self) -> list[str]:
        return sorted(self.by_name)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "items": [asdict(item) for item in self.items],
            "unique_names": self.names,
            "counts": {"items": len(self.items), "unique_names": len(self.names)},
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _safe_name(value: str) -> str:
    value = re.sub(r"[\\/:*?\"<>|\s]+", "_", value.strip())
    value = re.sub(r"_+", "_", value)
    return value.strip("_") or "item"


def _images_by_anchor(ws: Any) -> dict[int, list[Any]]:
    images_by_row: dict[int, list[Any]] = {}
    for image in getattr(ws, "_images", []):
        anchor = getattr(image, "anchor", None)
        try:
            row = anchor._from.row + 1
        except Exception:
            continue
        images_by_row.setdefault(row, []).append(image)
    return images_by_row


def _save_openpyxl_image(image: Any, output_path: Path) -> str | None:
    try:
        data = image._data()
    except Exception:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(data)
    return str(output_path)


def build_catalog(workbook_path: Path, image_output_dir: Path, sheet_name: str = "Sheet1") -> InventoryCatalog:
    wb = load_workbook(workbook_path, read_only=False, data_only=True)
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"Sheet {sheet_name!r} not found. Available sheets: {wb.sheetnames}")
    ws = wb[sheet_name]
    headers = [_clean(ws.cell(1, col).value) for col in range(1, ws.max_column + 1)]
    required = ["货架格挡（1~32）", "货架层数（1~3）", "货架格子", "物资类型（设备/工具/物料）", "物资名称", "物资的规格型号"]
    missing = [name for name in required if name not in headers]
    if missing:
        raise ValueError(f"Workbook is missing required headers: {missing}")

    col = {name: headers.index(name) + 1 for name in headers if name}
    images = _images_by_anchor(ws)
    items: list[InventoryItem] = []
    seen_ids: dict[str, int] = {}

    for row in range(2, ws.max_row + 1):
        name = _clean(ws.cell(row, col["物资名称"]).value)
        spec = _clean(ws.cell(row, col["物资的规格型号"]).value)
        if not name and not spec:
            continue
        base_id = _safe_name(f"{name}_{spec}")[:80]
        seen_ids[base_id] = seen_ids.get(base_id, 0) + 1
        item_id = f"{base_id}_{seen_ids[base_id]:03d}"

        example_path: str | None = None
        row_images = images.get(row, [])
        if row_images:
            out = image_output_dir / f"{row:04d}_{item_id}.jpeg"
            example_path = _save_openpyxl_image(row_images[0], out)

        items.append(
            InventoryItem(
                item_id=item_id,
                row=row,
                shelf_partition=_clean(ws.cell(row, col["货架格挡（1~32）"]).value),
                shelf_level=_clean(ws.cell(row, col["货架层数（1~3）"]).value),
                shelf_cell=_clean(ws.cell(row, col["货架格子"]).value),
                item_type=_clean(ws.cell(row, col["物资类型（设备/工具/物料）"]).value),
                name=name,
                spec=spec,
                spec_tokens=normalize_spec_tokens(spec),
                example_image=example_path,
            )
        )
    return InventoryCatalog(items)
