"""Depth-guided foreground ROI segmentation for Layer 1 / Layer 2 warehouse shelves.

Combines position-aware shelf bay windows (e.g. `2.1.2` -> Layer 1, `1.2.1` -> Layer 2,
with per-cabinet/grid bounds) and 16UC1 millimeter depth maps to:
1. Align 16:10 depth maps (640x400) to 4:3 RGB images (2592x1944) with isotropic 1:1 scaling.
2. Segment the foreground shelf & items ROI while masking out rear background shelves
   visible through the open rack and masking out adjacent layers.
3. Filter SAM candidates by both foreground ROI overlap and per-instance depth statistics.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
PRESETS_PATH = APP_DIR / "lower_shelf_rois.json"
LOC_PATTERN = re.compile(r"(?:^|[^0-9])([1-9][0-9]*)\.([12])\.([1-9][0-9]*)(?:[^0-9]|$)")
SHELF_PATTERN = re.compile(r"shelf_([1-9][0-9]*)_([12])_([1-9][0-9]*)", re.IGNORECASE)


@dataclass
class DepthRoiResult:
    location: str
    layer: int | None
    depth_path: Path | None
    bay_window: tuple[int, int, int, int]
    bay_window_norm: list[float]
    roi_bbox: tuple[int, int, int, int]
    roi_mask: np.ndarray
    aligned_depth: np.ndarray
    front_mm: float
    max_fg_mm: float
    fg_pixel_ratio: float
    masked_rgb: np.ndarray

    def to_summary(self) -> dict[str, Any]:
        return {
            "depth_roi_used": True,
            "location": self.location or "",
            "layer": self.layer,
            "depth_path": self.depth_path.name if self.depth_path else "",
            "bay_window": list(self.bay_window),
            "bay_window_norm": [round(float(v), 4) for v in self.bay_window_norm],
            "roi_bbox": list(self.roi_bbox),
            "front_mm": round(float(self.front_mm), 1),
            "max_fg_mm": round(float(self.max_fg_mm), 1),
            "fg_pixel_ratio": round(float(self.fg_pixel_ratio), 4),
        }


@lru_cache(maxsize=1)
def _load_layer2_rois() -> dict[str, list[float]]:
    if not PRESETS_PATH.is_file():
        return {}
    try:
        data = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
        return {
            loc: [float(x) for x in item["roi"]]
            for loc, item in data.get("locations", {}).items()
            if isinstance(item, dict) and isinstance(item.get("roi"), list) and len(item["roi"]) == 4
        }
    except Exception:
        return {}


@lru_cache(maxsize=4)
def _camera_sha_lookup() -> dict[str, dict[str, Any]]:
    """Map RGB SHA-256 -> {location, depth_path} from test/*_相机/图片索引.json."""
    mapping: dict[str, dict[str, Any]] = {}
    test_dir = REPO_ROOT / "test"
    if not test_dir.is_dir():
        return mapping
    for idx_path in sorted(test_dir.glob("*_相机/图片索引.json")):
        try:
            payload = json.loads(idx_path.read_text(encoding="utf-8"))
            folder = idx_path.parent
            for entry in payload.get("images", []):
                sha = str(entry.get("sha256", "")).lower()
                loc = str(entry.get("location", "")).strip()
                dep_name = entry.get("depth_filename")
                dep_path = (folder / dep_name) if dep_name and (folder / dep_name).is_file() else None
                if sha and (loc or dep_path):
                    if sha not in mapping or dep_path is not None:
                        mapping[sha] = {"location": loc, "depth_path": dep_path}
        except Exception:
            continue
    return mapping


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_location_code(text: str | None) -> tuple[str, int, int, int] | None:
    """Parse '<cabinet>.<layer>.<grid>' or 'shelf_<cabinet>_<layer>_<grid>'."""
    if not text:
        return None
    s = str(text).strip()
    m = SHELF_PATTERN.search(s)
    if m:
        cab, lay, grid = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{cab}.{lay}.{grid}", cab, lay, grid
    m = LOC_PATTERN.search(s)
    if m:
        cab, lay, grid = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{cab}.{lay}.{grid}", cab, lay, grid
    return None


def infer_location_and_layer(
    image_path: Path | str | None,
    explicit_location: str | None = None,
    explicit_layer: int | None = None,
) -> tuple[str, int | None]:
    """Infer normalized location '<cabinet>.<layer>.<grid>' and layer (1 or 2)."""
    parsed = parse_location_code(explicit_location)
    if parsed:
        return parsed[0], parsed[2]
    if image_path is not None:
        path = Path(image_path)
        # 1. Check filename (e.g. '2.1.2.png', 'shelf_2_1_2_rgb.png', '176000_2.1.2.png')
        parsed = parse_location_code(path.name)
        if parsed:
            return parsed[0], parsed[2]
        # 2. Check adjacent metadata / record JSON
        stem = path.stem
        base_prefix = re.sub(r"_(?:rgb|depth)$", "", stem, flags=re.IGNORECASE)
        for cand_rec in (
            path.with_name(f"{base_prefix}.record.json"),
            path.with_name(f"{base_prefix}_metadata.json"),
            path.with_name("record.json"),
        ):
            if cand_rec.is_file():
                try:
                    rec = json.loads(cand_rec.read_text(encoding="utf-8-sig"))
                    c, l, g = rec.get("cabinet"), rec.get("layer"), rec.get("grid")
                    if all(isinstance(v, int) and v > 0 for v in (c, l, g)):
                        return f"{c}.{l}.{g}", int(l)
                except Exception:
                    pass
        # 3. Check parent folder structure '<cab>号柜/<lay>层/<grid>格'
        parts_str = "/".join(path.parts[-4:])
        m_dir = re.search(r"([1-9][0-9]*)号柜/([12])层/([1-9][0-9]*)格", parts_str)
        if m_dir:
            c, l, g = int(m_dir.group(1)), int(m_dir.group(2)), int(m_dir.group(3))
            return f"{c}.{l}.{g}", l
        # 4. Fallback: check SHA-256 in camera index (handles WebUI uploaded files)
        if path.is_file():
            try:
                hit = _camera_sha_lookup().get(_file_sha256(path))
                if hit and hit.get("location"):
                    p2 = parse_location_code(hit["location"])
                    if p2:
                        return p2[0], p2[2]
            except Exception:
                pass
    if explicit_layer in (1, 2):
        return "", int(explicit_layer)
    return "", None


def find_paired_depth_path(
    image_path: Path | str | None,
    explicit_depth_path: Path | str | None = None,
) -> Path | None:
    """Locate the paired 16UC1 depth PNG for a given RGB image path."""
    if explicit_depth_path:
        dp = Path(explicit_depth_path)
        if dp.is_file():
            return dp
    if not image_path:
        return None
    path = Path(image_path)
    if not path.exists():
        return None
    parent = path.parent
    stem = path.stem
    if stem.lower().endswith("_depth"):
        return path
    base_prefix = stem[:-4] if stem.lower().endswith("_rgb") else stem
    candidates = [
        parent / f"{base_prefix}_depth.png",
        parent / f"{stem}_depth.png",
    ]
    # Check adjacent record/metadata JSON
    for rec_path in (
        parent / f"{base_prefix}.record.json",
        parent / f"{base_prefix}_metadata.json",
        parent / "record.json",
    ):
        if rec_path.is_file():
            try:
                rec = json.loads(rec_path.read_text(encoding="utf-8-sig"))
                df = rec.get("depth_file")
                if isinstance(df, str) and df.strip():
                    candidates.append(parent / df.strip())
                loc_rfid = rec.get("locationRfid")
                if isinstance(loc_rfid, str) and loc_rfid.strip():
                    candidates.append(parent / f"{loc_rfid.strip()}_depth.png")
            except Exception:
                pass
    # Also check if a parsed location matches '<loc>_depth.png' in test/2026-11-11-2_相机
    loc, _ = infer_location_and_layer(path)
    if loc:
        candidates.append(parent / f"{loc}_depth.png")
        # If the image came from test/2026-11-11-2_相机 or has a match by SHA-256
    for cand in candidates:
        if cand.is_file():
            return cand
    # Fallback: SHA-256 lookup against camera index (e.g. WebUI drag-and-drop upload)
    try:
        hit = _camera_sha_lookup().get(_file_sha256(path))
        if hit and hit.get("depth_path") and Path(hit["depth_path"]).is_file():
            return Path(hit["depth_path"])
    except Exception:
        pass
    return None


def read_depth_image(depth_path: Path | str) -> np.ndarray:
    """Read a 16-bit millimeter depth image (16UC1 PNG)."""
    data = np.fromfile(str(depth_path), dtype=np.uint8)
    dep = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if dep is None or dep.ndim != 2:
        raise ValueError(f"无法读取有效的单通道 Depth 图像: {depth_path}")
    return dep.astype(np.uint16)


def align_depth_to_rgb(dep: np.ndarray, rgb_shape: tuple[int, int]) -> np.ndarray:
    """Map 16:10 depth map (e.g. 640x400) to 4:3 RGB frame (e.g. 2592x1944) with isotropic 1:1 scaling."""
    h, w = rgb_shape[:2]
    dh, dw = dep.shape[:2]
    rgb_aspect = w / max(1, h)
    dep_aspect = dw / max(1, dh)
    if abs(dep_aspect - rgb_aspect) < 0.03:
        return cv2.resize(dep, (w, h), interpolation=cv2.INTER_NEAREST)
    scale = w / max(1, dw)
    scaled_dh = int(round(dh * scale))
    if scaled_dh < h:
        dep_scaled = cv2.resize(dep, (w, scaled_dh), interpolation=cv2.INTER_NEAREST)
        y0 = (h - scaled_dh) // 2
        pad_top = y0
        pad_bot = h - scaled_dh - y0
        top_strip = np.max(dep_scaled[: max(1, int(scaled_dh * 0.06)), :], axis=0, keepdims=True)
        out = np.zeros((h, w), dtype=dep.dtype)
        out[:pad_top, :] = top_strip
        out[pad_top : pad_top + scaled_dh, :] = dep_scaled
        return out
    return cv2.resize(dep, (w, h), interpolation=cv2.INTER_NEAREST)


def get_bay_window(
    location: str | None = None,
    layer: int | None = None,
    dep_aligned: np.ndarray | None = None,
) -> list[float]:
    """Return normalized [x1, y1, x2, y2] bay interior search window based on location & layer."""
    parsed = parse_location_code(location)
    rois_v2 = _load_layer2_rois()
    if parsed:
        loc, cab, lay, grid = parsed
        if grid == 1:
            x1, x2 = 0.12, 0.90
        elif grid == 4:
            x1, x2 = 0.08, 0.87
        else:
            x1, x2 = 0.09, 0.89

        if lay == 1:
            if cab == 1:
                return [0.07, 0.05, 0.94, 0.86]
            if cab in (3, 4, 7):
                return [x1, 0.38, x2, 0.83]
            if cab == 8:
                return [x1, 0.40, x2, 0.83]
            return [x1, 0.34, x2, 0.83]
        else:
            if cab == 1:
                return [0.06, 0.00, 0.95, 0.45]
            if cab == 8:
                return [x1, 0.02, x2, 0.39]
            if cab == 6 and grid == 2:
                return [x1, 0.04, 0.86, 0.43]
            if loc in rois_v2:
                rx1, ry1, rx2, ry2 = rois_v2[loc]
                return [max(x1, rx1), max(0.02, ry1 - 0.02), min(x2, rx2), min(0.65, ry2 + 0.02)]
            return [x1, 0.04, x2, 0.45]

    if layer == 1:
        return [0.09, 0.35, 0.89, 0.83]
    if layer == 2:
        return [0.09, 0.04, 0.89, 0.50]

    # If neither location nor layer is known, infer whether upper or lower half has closer shelf pallet
    if dep_aligned is not None:
        h, w = dep_aligned.shape[:2]
        top_fg = np.count_nonzero((dep_aligned[int(0.08 * h) : int(0.45 * h), int(0.15 * w) : int(0.85 * w)] >= 1300) &
                                  (dep_aligned[int(0.08 * h) : int(0.45 * h), int(0.15 * w) : int(0.85 * w)] <= 2150))
        bot_fg = np.count_nonzero((dep_aligned[int(0.45 * h) : int(0.83 * h), int(0.15 * w) : int(0.85 * w)] >= 1300) &
                                  (dep_aligned[int(0.45 * h) : int(0.83 * h), int(0.15 * w) : int(0.85 * w)] <= 2300))
        if top_fg > bot_fg * 1.15:
            return [0.09, 0.04, 0.89, 0.50]
    return [0.09, 0.35, 0.89, 0.83]


def prepare_soft_masked_image(
    rgb: np.ndarray,
    roi_mask: np.ndarray,
    aligned_depth: np.ndarray | None = None,
    max_fg_mm: float = 2300.0,
) -> np.ndarray:
    """Keep foreground ROI sharp and preserve rack beam context while blurring deep background shelves."""
    h, w = rgb.shape[:2]
    rad = max(14, int(round(min(h, w) * 0.02)))
    dilated = cv2.dilate(roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad * 2 + 1, rad * 2 + 1)))
    roi_alpha = cv2.GaussianBlur(dilated.astype(np.float32), (41, 41), 12.0)[:, :, None]
    bg_blur = cv2.GaussianBlur(rgb, (81, 81), 28.0).astype(np.float32)
    if aligned_depth is not None and aligned_depth.shape[:2] == (h, w):
        bg_holes = ((aligned_depth > max_fg_mm + 40.0) & (roi_mask == 0)).astype(np.uint8)
        bg_holes = cv2.morphologyEx(bg_holes, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        hole_alpha = cv2.GaussianBlur(bg_holes.astype(np.float32), (31, 31), 9.0)[:, :, None]
        # Blur and dim deep background holes (depth > max_fg_mm), lightly attenuate non-ROI rack context
        context_rgb = rgb.astype(np.float32) * (0.72 + 0.28 * roi_alpha)
        out = context_rgb * (1.0 - hole_alpha) + (bg_blur * 0.28) * hole_alpha
        return np.clip(out, 0, 255).astype(np.uint8)
    bg_dim = bg_blur * 0.25
    return np.clip(rgb.astype(np.float32) * roi_alpha + bg_dim * (1.0 - roi_alpha), 0, 255).astype(np.uint8)


def compute_depth_roi(
    rgb: np.ndarray,
    dep: np.ndarray,
    location: str | None = None,
    layer: int | None = None,
    depth_path: Path | None = None,
) -> DepthRoiResult:
    """Segment the target shelf layer's foreground ROI using position prior + depth map."""
    h, w = rgb.shape[:2]
    loc_norm, inferred_layer = infer_location_and_layer(depth_path, explicit_location=location, explicit_layer=layer)
    dep_full = align_depth_to_rgb(dep, (h, w))

    gw, gh = 640, max(1, int(round(640 * h / max(1, w))))
    dep_grid = cv2.resize(dep_full, (gw, gh), interpolation=cv2.INTER_NEAREST)

    bx1, by1, bx2, by2 = get_bay_window(loc_norm, inferred_layer, dep_grid)
    dx1, dy1, dx2, dy2 = (
        int(round(bx1 * gw)),
        int(round(by1 * gh)),
        int(round(bx2 * gw)),
        int(round(by2 * gh)),
    )
    sub = dep_grid[dy1:dy2, dx1:dx2]
    sh, sw = sub.shape

    lower_sub = sub[sh // 2 :, :]
    fg_seed = lower_sub[(lower_sub >= 1200) & (lower_sub <= 2350)]
    if len(fg_seed) >= 80:
        front_mm = float(np.percentile(fg_seed, 20))
        max_fg_mm = min(2440.0, max(2220.0, front_mm + 440.0))
    else:
        front_mm = 1920.0
        max_fg_mm = 2360.0

    is_fg_depth = (sub >= 1200) & (sub <= max_fg_mm)
    is_bg_depth = sub > max_fg_mm
    is_zero = sub == 0

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fg_clean = cv2.morphologyEx(is_fg_depth.astype(np.uint8), cv2.MORPH_OPEN, k_open)
    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, k_close)

    # Suppress narrow vertical rack column remnants along left/right edges in upper 40% of window
    edge_w = max(4, int(sw * 0.06))
    fg_clean[: int(sh * 0.40), :edge_w] = 0
    fg_clean[: int(sh * 0.40), sw - edge_w :] = 0

    # Unenclosed zero-depth pixels (e.g. black toolboxes or specular metal on the pallet)
    # are kept in the lower pallet deck zone when not adjacent to background depth
    pallet_zone = np.arange(sh)[:, None] >= int(sh * 0.48)
    bg_dilated = cv2.dilate(is_bg_depth.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    keep_sub = (fg_clean > 0) | (is_zero & (~bg_dilated) & pallet_zone)

    keep_u8 = keep_sub.astype(np.uint8) * 255
    keep_u8 = cv2.morphologyEx(keep_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    keep_u8 = cv2.morphologyEx(keep_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    if not np.any(keep_u8):
        keep_u8 = np.full((sh, sw), 255, dtype=np.uint8)

    full_mask_g = np.zeros((gh, gw), dtype=np.uint8)
    full_mask_g[dy1:dy2, dx1:dx2] = (keep_u8 > 0).astype(np.uint8)
    roi_mask = cv2.resize(full_mask_g, (w, h), interpolation=cv2.INTER_NEAREST)

    wx1, wy1, wx2, wy2 = (
        int(round(bx1 * w)),
        int(round(by1 * h)),
        int(round(bx2 * w)),
        int(round(by2 * h)),
    )
    ys, xs = np.where(roi_mask > 0)
    if len(xs):
        rx1, ry1, rx2, ry2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
    else:
        rx1, ry1, rx2, ry2 = wx1, wy1, wx2, wy2

    fg_pixel_ratio = float(np.count_nonzero(roi_mask)) / max(1, h * w)
    masked_rgb = prepare_soft_masked_image(rgb, roi_mask, aligned_depth=dep_full, max_fg_mm=max_fg_mm)
    return DepthRoiResult(
        location=loc_norm,
        layer=inferred_layer,
        depth_path=depth_path,
        bay_window=(wx1, wy1, wx2, wy2),
        bay_window_norm=[bx1, by1, bx2, by2],
        roi_bbox=(rx1, ry1, rx2, ry2),
        roi_mask=roi_mask,
        aligned_depth=dep_full,
        front_mm=front_mm,
        max_fg_mm=max_fg_mm,
        fg_pixel_ratio=fg_pixel_ratio,
        masked_rgb=masked_rgb,
    )


def filter_sam_candidate_by_depth(
    mask: np.ndarray,
    roi_result: DepthRoiResult,
) -> tuple[bool, np.ndarray, tuple[int, int, int, int], dict[str, Any]]:
    """Validate and clip a SAM candidate mask against the Depth ROI and raw millimeter depth."""
    h, w = roi_result.roi_mask.shape[:2]
    m = (mask > 0) if mask.shape[:2] == (h, w) else (cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0)
    m_pixels = int(np.count_nonzero(m))
    if m_pixels < 80:
        return False, np.zeros((h, w), dtype=np.uint8), (0, 0, 0, 0), {"reason": "mask_too_small"}

    wx1, wy1, wx2, wy2 = roi_result.bay_window
    bay_mask = np.zeros((h, w), dtype=bool)
    bay_mask[wy1:wy2, wx1:wx2] = True
    roi_bool = roi_result.roi_mask > 0

    in_bay_ratio = int(np.count_nonzero(m & bay_mask)) / m_pixels
    in_roi_ratio = int(np.count_nonzero(m & roi_bool)) / m_pixels
    if in_bay_ratio < 0.65:
        return False, np.zeros((h, w), dtype=np.uint8), (0, 0, 0, 0), {"reason": "outside_bay_window", "in_bay_ratio": round(in_bay_ratio, 3)}
    if in_roi_ratio < 0.50:
        return False, np.zeros((h, w), dtype=np.uint8), (0, 0, 0, 0), {"reason": "outside_depth_roi", "in_roi_ratio": round(in_roi_ratio, 3)}

    clipped_bool = m & bay_mask
    mys, mxs = np.where(clipped_bool)
    if not len(mxs):
        return False, np.zeros((h, w), dtype=np.uint8), (0, 0, 0, 0), {"reason": "empty_after_clip"}
    bx1, by1, bx2, by2 = int(mxs.min()), int(mys.min()), int(mxs.max() + 1), int(mys.max() + 1)

    # Reject full-width shelf pallet bar at the bottom of the bay window
    if (bx2 - bx1) > 0.78 * (wx2 - wx1) and by1 > wy1 + 0.55 * (wy2 - wy1):
        return False, np.zeros((h, w), dtype=np.uint8), (0, 0, 0, 0), {"reason": "shelf_pallet_bar"}

    # Reject narrow vertical/diagonal rack frame struts on the far left/right border of the bay window
    bw, bh = bx2 - bx1, by2 - by1
    if bh > 1.8 * max(1, bw) and (bx2 <= wx1 + int(0.08 * (wx2 - wx1)) or bx1 >= wx2 - int(0.08 * (wx2 - wx1))):
        return False, np.zeros((h, w), dtype=np.uint8), (0, 0, 0, 0), {"reason": "border_frame_strut"}

    dep_full = roi_result.aligned_depth
    max_fg_mm = roi_result.max_fg_mm
    valid_depths = dep_full[clipped_bool & (dep_full > 0)]
    metrics: dict[str, Any] = {
        "in_bay_ratio": round(in_bay_ratio, 3),
        "in_roi_ratio": round(in_roi_ratio, 3),
        "valid_depth_pixels": int(len(valid_depths)),
    }
    if len(valid_depths) >= 25:
        med_d = float(np.median(valid_depths))
        p25_d = float(np.percentile(valid_depths, 25))
        bg_frac = float(np.mean(valid_depths > max_fg_mm + 40.0))
        metrics.update({"median_depth_mm": round(med_d, 1), "p25_depth_mm": round(p25_d, 1), "bg_depth_fraction": round(bg_frac, 3)})
        if med_d > max_fg_mm + 30.0 or p25_d > max_fg_mm or bg_frac > 0.45:
            metrics["reason"] = "background_depth"
            return False, np.zeros((h, w), dtype=np.uint8), (0, 0, 0, 0), metrics
    else:
        # Zero-depth dark/specular candidate must rest on the lower shelf pallet deck
        if by2 < wy1 + 0.55 * (wy2 - wy1):
            metrics["reason"] = "floating_zero_depth_background"
            return False, np.zeros((h, w), dtype=np.uint8), (0, 0, 0, 0), metrics

    return True, clipped_bool.astype(np.uint8), (bx1, by1, bx2, by2), metrics


_IMAGE_EXTS = ("png", "jpg", "jpeg")


def _find_depth_beside_rgb(rgb_path: Path, loc: str, cab: int, lay: int, grid: int) -> Path | None:
    parent = rgb_path.parent
    base_stem = re.sub(r"_rgb$", "", rgb_path.stem, flags=re.IGNORECASE)
    candidates: list[Path] = [
        parent / f"shelf_{cab}_{lay}_{grid}_depth.png",
        parent / f"{loc}_depth.png",
        parent / f"{base_stem}_depth.png",
        parent / "depth.png",
    ]
    for rec_path in (
        parent / f"shelf_{cab}_{lay}_{grid}_metadata.json",
        parent / f"{loc}.record.json",
        parent / f"{base_stem}.record.json",
        parent / "record.json",
    ):
        if rec_path.is_file():
            try:
                rec = json.loads(rec_path.read_text(encoding="utf-8-sig"))
                df = rec.get("depth_file")
                if isinstance(df, str) and df.strip():
                    candidates.append(parent / df.strip())
            except Exception:
                pass
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_location_in_directory(
    directory: Path | str,
    location: str,
) -> tuple[Path | None, Path | None]:
    """Resolve (rgb_path, depth_path) for a location inside a camera/batch directory."""
    parsed = parse_location_code(location)
    if not parsed:
        return None, None
    loc, cab, lay, grid = parsed
    root = Path(directory)
    if not root.is_dir():
        return None, None

    bases = [root]
    try:
        subdirs = [d for d in root.iterdir() if d.is_dir()]
        if len(subdirs) == 1:
            bases.append(subdirs[0])
    except OSError:
        pass

    for base in bases:
        grid_dir = base / f"{cab}号柜" / f"{lay}层" / f"{grid}格"
        rgb_candidates: list[Path] = []
        for ext in _IMAGE_EXTS:
            rgb_candidates.append(grid_dir / f"shelf_{cab}_{lay}_{grid}_rgb.{ext}")
        for ext in _IMAGE_EXTS:
            rgb_candidates.append(grid_dir / f"image.{ext}")
        for ext in _IMAGE_EXTS:
            rgb_candidates.append(base / f"{loc}.{ext}")
        for ext in _IMAGE_EXTS:
            rgb_candidates.append(base / f"shelf_{cab}_{lay}_{grid}_rgb.{ext}")

        rgb_path: Path | None = None
        for cand in rgb_candidates:
            if cand.is_file():
                rgb_path = cand
                break
        if rgb_path is None and grid_dir.is_dir():
            for child in sorted(grid_dir.iterdir()):
                if not child.is_file():
                    continue
                suf = child.suffix.lower().lstrip(".")
                stem_l = child.stem.lower()
                if suf in _IMAGE_EXTS and not stem_l.endswith("_depth") and stem_l != "depth":
                    rgb_path = child
                    break
        if rgb_path is not None:
            dep_path = _find_depth_beside_rgb(rgb_path, loc, cab, lay, grid)
            return rgb_path, dep_path
    return None, None


def scan_batch_directory(directory: Path | str) -> list[dict[str, Any]]:
    """Scan a batch/camera directory and return available locations with paired RGB/Depth paths."""
    root = Path(directory)
    if not root.is_dir():
        return []

    found: dict[str, dict[str, Any]] = {}
    for cab in range(1, 9):
        for lay in (1, 2):
            for grid in range(1, 5):
                loc = f"{cab}.{lay}.{grid}"
                rgb_path, dep_path = resolve_location_in_directory(root, loc)
                if rgb_path is not None:
                    found[loc] = {
                        "location": loc,
                        "layer": lay,
                        "rgb_path": rgb_path,
                        "depth_path": dep_path,
                        "has_depth": dep_path is not None,
                        "_sort": (cab, lay, grid),
                    }

    # Also scan up to 4 levels deep for any extra <cab>.<lay>.<grid> locations outside 1..8
    root_depth = len(root.parts)
    for cur_root, dirs, files in os.walk(root):
        cur_path = Path(cur_root)
        rel_depth = len(cur_path.parts) - root_depth
        if rel_depth >= 4:
            dirs[:] = []
        for fname in sorted(files):
            fpath = cur_path / fname
            if fpath.suffix.lower().lstrip(".") not in _IMAGE_EXTS:
                continue
            stem_l = fpath.stem.lower()
            if stem_l.endswith("_depth") or stem_l == "depth":
                continue
            parsed = parse_location_code(fpath.stem)
            if parsed is None:
                m_dir = re.search(r"([1-9][0-9]*)号柜[/\\]([12])层[/\\]([1-9][0-9]*)格", str(cur_path))
                if m_dir:
                    c, l, g = int(m_dir.group(1)), int(m_dir.group(2)), int(m_dir.group(3))
                    parsed = (f"{c}.{l}.{g}", c, l, g)
            if parsed is None:
                continue
            loc, cab, lay, grid = parsed
            if loc in found:
                continue
            dep_path = _find_depth_beside_rgb(fpath, loc, cab, lay, grid)
            found[loc] = {
                "location": loc,
                "layer": lay,
                "rgb_path": fpath,
                "depth_path": dep_path,
                "has_depth": dep_path is not None,
                "_sort": (cab, lay, grid),
            }

    items = sorted(found.values(), key=lambda x: x["_sort"])
    for item in items:
        item.pop("_sort", None)
    return items
