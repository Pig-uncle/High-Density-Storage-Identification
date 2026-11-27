"""Read Excel embedded in-cell image links without rewriting the workbook."""
from __future__ import annotations

import posixpath
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOC_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
RICH = "http://schemas.microsoft.com/office/spreadsheetml/2017/richdata"
REL = "http://schemas.microsoft.com/office/spreadsheetml/2022/richvaluerel"


def embedded_cell_images(path: Path, sheet_name: str) -> dict[str, str]:
    """Return exact cell -> ZIP member mapping; fail closed on malformed links."""
    if path.suffix.lower() != ".xlsx":
        return {}
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        required = {"xl/metadata.xml", "xl/richData/rdrichvalue.xml", "xl/richData/richValueRel.xml", "xl/richData/_rels/richValueRel.xml.rels"}
        if not required <= names:
            return {}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet = next((x for x in workbook.findall(f".//{{{MAIN}}}sheet") if x.get("name") == sheet_name), None)
        if sheet is None:
            raise ValueError(f"Unknown worksheet: {sheet_name}")
        wb_rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        sheet_rel = sheet.get(f"{{{DOC_REL}}}id")
        targets = {r.get("Id"): r.get("Target") for r in wb_rels.findall(f"{{{PKG_REL}}}Relationship")}
        target = targets.get(sheet_rel)
        if not target:
            raise ValueError("Worksheet relationship missing")
        sheet_member = posixpath.normpath(posixpath.join("xl", target.lstrip("/"))) if not target.startswith("/") else target.lstrip("/")
        sheet_xml = ET.fromstring(archive.read(sheet_member))
        meta = ET.fromstring(archive.read("xl/metadata.xml"))
        future = meta.find(f"{{{MAIN}}}futureMetadata[@name='XLRICHVALUE']")
        values = meta.find(f"{{{MAIN}}}valueMetadata")
        if future is None or values is None:
            raise ValueError("Rich-image metadata is incomplete")
        future_ids = []
        for block in future.findall(f"{{{MAIN}}}bk"):
            rvb = block.find(f".//{{{RICH}}}rvb")
            future_ids.append(int(rvb.get("i")) if rvb is not None else None)
        metadata_indices = []
        for block in values.findall(f"{{{MAIN}}}bk"):
            rc = block.find(f"{{{MAIN}}}rc")
            if rc is None or rc.get("t") != "1":
                raise ValueError("Unsupported value metadata type")
            metadata_indices.append(int(rc.get("v")))
        rich = ET.fromstring(archive.read("xl/richData/rdrichvalue.xml"))
        rich_indices = [int(rv.find(f"{{{RICH}}}v").text) for rv in rich.findall(f"{{{RICH}}}rv")]
        relations = ET.fromstring(archive.read("xl/richData/richValueRel.xml"))
        relation_ids = [x.get(f"{{{DOC_REL}}}id") for x in relations.findall(f"{{{REL}}}rel")]
        image_rels = ET.fromstring(archive.read("xl/richData/_rels/richValueRel.xml.rels"))
        image_targets = {r.get("Id"): r.get("Target") for r in image_rels.findall(f"{{{PKG_REL}}}Relationship") if r.get("TargetMode") != "External" and r.get("Type", "").endswith("/image")}
        result = {}
        for cell in sheet_xml.findall(f".//{{{MAIN}}}c[@vm]"):
            try:
                metadata_idx = metadata_indices[int(cell.get("vm")) - 1]
                rich_idx = future_ids[metadata_idx]
                relation_idx = rich_indices[rich_idx]
                image_target = image_targets[relation_ids[relation_idx]]
                member = posixpath.normpath(posixpath.join("xl/richData", image_target))
                if not member.startswith("xl/media/") or member not in names:
                    raise ValueError("Invalid embedded image target")
                result[cell.get("r")] = member
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Cannot resolve image in cell {cell.get('r')}") from exc
        return result
