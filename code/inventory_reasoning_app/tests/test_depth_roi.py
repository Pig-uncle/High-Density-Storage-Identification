"""Unit and integration tests for Depth-guided Layer 1 / Layer 2 ROI segmentation."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP.parent / "inventory_count_app"))

import depth_roi
import photo_change as photo
import photo_change_matching as pm
import run_text_prompt_count as runner
import web_app as web


class DepthRoiTests(unittest.TestCase):
    def test_location_and_layer_parsing(self):
        self.assertEqual(depth_roi.infer_location_and_layer(Path("2.1.2.png")), ("2.1.2", 1))
        self.assertEqual(depth_roi.infer_location_and_layer(Path("1.2.1.png")), ("1.2.1", 2))
        self.assertEqual(depth_roi.infer_location_and_layer(Path("shelf_6_2_3_rgb.png")), ("6.2.3", 2))
        self.assertEqual(depth_roi.infer_location_and_layer(Path("unknown.png"), explicit_location="8.1.3"), ("8.1.3", 1))

    def test_bay_window_differs_by_layer_and_cabinet(self):
        # 2.1.2 is Layer 1 (lower shelf), 1.2.1 and 2.2.1 are Layer 2 (upper shelf)
        w_212 = depth_roi.get_bay_window("2.1.2")
        w_121 = depth_roi.get_bay_window("1.2.1")
        w_311 = depth_roi.get_bay_window("3.1.1")
        w_321 = depth_roi.get_bay_window("3.2.1")
        # Layer 1 window is lower (larger y1, y2) than Layer 2 window
        self.assertGreater(w_212[1], w_121[1])
        self.assertGreater(w_212[3], w_121[3])
        # Cabinet 3 Layer 1 starts lower than Cabinet 2 Layer 1 to exclude visible Layer 2 crossbeam
        self.assertGreater(w_311[1], w_212[1])
        # Cabinet 3 Layer 2 is lower than Cabinet 1 Layer 2
        self.assertGreater(w_321[1], w_121[1])

    def test_real_imported_depth_pair_discovery_and_segmentation(self):
        cam_dir = ROOT / "test/2026-11-11-2_相机"
        if not cam_dir.is_dir():
            self.skipTest("2026-11-11-2_相机 not imported yet")
        for loc, expected_layer in (("2.1.2", 1), ("1.2.1", 2), ("6.2.3", 2), ("8.1.3", 1)):
            rgb_path = cam_dir / f"{loc}.png"
            dep_path = depth_roi.find_paired_depth_path(rgb_path)
            self.assertIsNotNone(dep_path, f"Missing paired depth for {loc}")
            self.assertEqual(dep_path.name, f"{loc}_depth.png")
            loc_inferred, layer_inferred = depth_roi.infer_location_and_layer(rgb_path)
            self.assertEqual((loc_inferred, layer_inferred), (loc, expected_layer))

            rgb = runner.read_image(rgb_path)
            dep = depth_roi.read_depth_image(dep_path)
            # Verify RGB (1944, 2592, 3) and Depth (400, 640) have different resolutions and are scaled to match
            self.assertEqual(rgb.shape[:2], (1944, 2592))
            self.assertEqual(dep.shape[:2], (400, 640))
            res = depth_roi.compute_depth_roi(rgb, dep, location=loc_inferred, layer=layer_inferred, depth_path=dep_path)
            self.assertEqual(res.location, loc)
            self.assertEqual(res.layer, expected_layer)
            self.assertEqual(res.roi_mask.shape, rgb.shape[:2])
            self.assertEqual(res.aligned_depth.shape, rgb.shape[:2])
            self.assertTrue(0.03 < res.fg_pixel_ratio < 0.75)
            self.assertTrue(2150.0 <= res.max_fg_mm <= 2450.0)

    def test_candidate_depth_filtering_rejects_background_and_other_layer(self):
        h, w = 480, 640
        rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        dep = np.full((400, 640), 2800, dtype=np.uint16)  # Far background (2800mm)
        # Put a foreground object on Layer 1 (lower half) at 1950mm
        dep[240:340, 180:360] = 1950
        res = depth_roi.compute_depth_roi(rgb, dep, location="2.1.2", layer=1)

        # 1) Candidate on foreground object (depth=1950mm inside Layer 1 bay window) -> kept
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        fg_mask[290:370, 200:340] = 1
        kept, clipped, bbox, metrics = depth_roi.filter_sam_candidate_by_depth(fg_mask, res)
        self.assertTrue(kept, f"Foreground candidate should be kept: {metrics}")
        self.assertGreater(np.count_nonzero(clipped), 0)

        # 2) Candidate on background shelf (depth=2800mm) -> rejected
        bg_mask = np.zeros((h, w), dtype=np.uint8)
        bg_mask[220:275, 400:500] = 1
        kept_bg, _, _, metrics_bg = depth_roi.filter_sam_candidate_by_depth(bg_mask, res)
        self.assertFalse(kept_bg, f"Background candidate should be rejected: {metrics_bg}")

        # 3) Candidate on Layer 2 (upper half, outside Layer 1 bay window) -> rejected
        other_layer_mask = np.zeros((h, w), dtype=np.uint8)
        other_layer_mask[40:120, 200:340] = 1
        kept_other, _, _, metrics_other = depth_roi.filter_sam_candidate_by_depth(other_layer_mask, res)
        self.assertFalse(kept_other, f"Other-layer candidate should be rejected: {metrics_other}")

    def test_photo_change_integrates_depth_roi_and_scales_resolution(self):
        # Create a 480x640 RGB pair and a 200x320 Depth map (different resolution)
        h, w = 480, 640
        rng = np.random.default_rng(42)
        base_rgb = rng.integers(60, 180, size=(h, w, 3), dtype=np.uint8)
        dep_small = np.full((200, 320), 2850, dtype=np.uint16)  # Background 2850mm
        # Foreground shelf region on Layer 2 (1.2.1 -> upper portion) at 1700mm
        dep_small[20:75, 40:280] = 1700
        ok1, rgb_buf = cv2.imencode(".png", base_rgb)
        ok2, dep_buf = cv2.imencode(".png", dep_small)
        self.assertTrue(ok1 and ok2)
        rgb_bytes = rgb_buf.tobytes()
        dep_bytes = dep_buf.tobytes()

        # Candidate 0: inside Layer 2 foreground depth ROI; Candidate 1: in background (depth=2850mm)
        fg_cand_mask = np.zeros((h, w), dtype=np.uint8)
        fg_cand_mask[60:150, 120:260] = 1
        bg_cand_mask = np.zeros((h, w), dtype=np.uint8)
        bg_cand_mask[300:380, 120:260] = 1
        cands = [
            SimpleNamespace(mask=fg_cand_mask, sam3_score=0.92),
            SimpleNamespace(mask=bg_cand_mask, sam3_score=0.95),
        ]

        class FakeClip:
            def __init__(self, *args, **kwargs):
                self.last_batch_sizes = [2]
            def image_vectors(self, paths, batch_size=4):
                return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(paths), 1))

        settings = dict(
            sam3_model_dir=APP / "missing",
            mobileclip_model_dir=APP / "missing",
            device="cpu",
            sam3_prompts="equipment",
            sam3_threshold=0.15,
            sam3_mask_threshold=0.5,
            sam3_long_side=768,
            min_area_ratio=0.002,
            max_area_ratio=0.85,
            dedupe_iou=0.8,
            dedupe_containment=0.98,
            max_candidates=0,
        )
        params = dict(min_ecc=0.79, pixel_threshold=35, min_change_fraction=0.0015, similarity=0.8, movement=0.04)
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as tmp, \
             patch.object(photo, "RECORDS", Path(tmp)), \
             patch("photo_change_cache.fingerprint", side_effect=OSError("skip cache")), \
             patch("sam3_concept_adapter.SAM3ConceptAdapter"), \
             patch("run_text_prompt_count.collect_sam3_candidates", return_value=(cands, {})), \
             patch("run_text_prompt_count.clear_cuda"), \
             patch("mobileclip_classifier.MobileCLIPClassifier", FakeClip):
            res = photo.run(
                "1.2.1",
                rgb_bytes,
                rgb_bytes,
                params,
                SimpleNamespace(**settings),
                lambda _: None,
                after_depth_data=dep_bytes,
            )
            self.assertTrue(res.get("depth_roi", {}).get("depth_roi_used"))
            self.assertEqual(res["depth_roi"]["layer"], 2)
            self.assertEqual(res["depth_roi"]["rgb_shape"], [h, w])
            self.assertEqual(res["depth_roi"]["depth_shape"], [200, 320])
            # Only the 1 foreground candidate should survive; the background candidate is filtered out
            self.assertEqual(res["candidate_counts"], {"before": 1, "after": 1})
            self.assertIn("depth_roi_mask", res["files"])

    def test_image_paths_excludes_depth_pngs_in_directory_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "2.1.2.png").write_bytes(b"rgb")
            (root / "2.1.2_depth.png").write_bytes(b"dep")
            found = runner.image_paths(root, 0)
            self.assertEqual([p.name for p in found], ["2.1.2.png"])

    def test_scan_and_resolve_batch_directories(self):
        dir_depth = ROOT / "data/2026-11-11-2"
        if not dir_depth.is_dir():
            self.skipTest("data/2026-11-11-2 not present")
        items = depth_roi.scan_batch_directory(dir_depth)
        self.assertEqual(len(items), 64)
        self.assertTrue(all(x["has_depth"] for x in items))
        rgb_212, dep_212 = depth_roi.resolve_location_in_directory(dir_depth, "2.1.2")
        self.assertIsNotNone(rgb_212)
        self.assertIsNotNone(dep_212)
        self.assertEqual(rgb_212.name, "shelf_2_1_2_rgb.png")
        self.assertEqual(dep_212.name, "shelf_2_1_2_depth.png")

        dir_old = ROOT / "data/2026-11-10"
        if dir_old.is_dir():
            old_items = depth_roi.scan_batch_directory(dir_old)
            self.assertEqual(len(old_items), 64)
            self.assertFalse(any(x["has_depth"] for x in old_items))

    def test_web_batch_scan_and_resolve_dirs_apis(self):
        dir_depth = ROOT / "data/2026-11-11-2"
        if not dir_depth.is_dir():
            self.skipTest("data/2026-11-11-2 not present")
        session = web.SessionState()
        with patch.object(web, "SESSION", session):
            scan_res = web.api_batch_scan(web.BatchScanPayload(batch_dir=str(dir_depth)))
            self.assertEqual(scan_res["count"], 64)
            self.assertEqual(scan_res["depth_count"], 64)

            resolve_res = web.api_photo_change_resolve_dirs(
                web.PhotoChangeResolvePayload(
                    location="1.2.1",
                    before_dir="test/2026-11-11_相机" if (ROOT / "test/2026-11-11_相机").is_dir() else "",
                    after_dir=str(dir_depth),
                    use_depth_roi=True,
                )
            )
            self.assertTrue(resolve_res["after"]["found"])
            self.assertTrue(resolve_res["after"]["has_depth"])
            self.assertEqual(resolve_res["after"]["rgb_name"], "shelf_1_2_1_rgb.png")
            self.assertEqual(resolve_res["after"]["depth_name"], "shelf_1_2_1_depth.png")

            presets_res = web.photo_change_presets()
            self.assertEqual(len([k for k, v in presets_res["locations"].items() if v.get("review_warning")]), 5)
            self.assertFalse(any(v.get("review_warning") for v in presets_res["depth_locations"].values()))
            self.assertTrue(all(v.get("depth_only_reference") and v.get("depth_note") for v in presets_res["depth_locations"].values()))

    def test_real_512_glare_and_shift_alignment_with_depth_roi(self):
        dir_a = ROOT / "test/2026-11-18-1_相机"
        dir_b = ROOT / "test/2026-11-18-2_相机"
        if not (dir_a / "5.1.2.png").is_file() or not (dir_b / "5.1.2.png").is_file():
            self.skipTest("2026-11-18 5.1.2 test pair not present")
        before = runner.read_image(dir_a / "5.1.2.png")
        after = runner.read_image(dir_b / "5.1.2.png")
        dep_a = depth_roi.read_depth_image(dir_a / "5.1.2_depth.png")
        dep_b = depth_roi.read_depth_image(dir_b / "5.1.2_depth.png")
        roi_a = depth_roi.compute_depth_roi(before, dep_a, location="5.1.2")
        roi_b = depth_roi.compute_depth_roi(after, dep_b, location="5.1.2")
        roi = list(depth_roi.get_bay_window("5.1.2"))
        details = {}
        fallback_masks = photo._depth_alignment_masks(before, roi_a)
        aligned, warp, ecc = photo.align(
            before, after, roi, min_ecc=0.79, details=details,
            allow_glare_sift=True, fallback_masks=fallback_masks,
        )
        fg = photo._refine_foreground_parallax(
            before, after, warp, roi_a, after_aligned_depth=roi_b.aligned_depth, min_ecc=0.79
        )
        self.assertIsNotNone(fg)
        _, _, fg_ecc, _ = fg
        self.assertGreaterEqual(max(ecc, fg_ecc), 0.79)
        self.assertEqual(aligned.shape, before.shape)

    def test_dual_depth_pixel_changes_suppresses_glare_preserves_real_changes(self):
        h, w = 240, 320
        rng = np.random.default_rng(7)
        # Textured shelf pattern so ZNCC can track local structure under sunlight wash
        base = rng.integers(55, 115, size=(h, w, 3), dtype=np.uint8)
        base = cv2.GaussianBlur(base, (3, 3), 0)
        scope = np.zeros((h, w), np.uint8)
        scope[20:220, 20:300] = 1
        dep = np.full((h, w), 1800, dtype=np.uint16)
        roi = [0.06, 0.08, 0.94, 0.92]

        # 1) Strong localized sunlight wash + specular highlight with static depth -> suppressed
        glared = np.clip(base.astype(np.int16) * 1.45 + 65, 0, 255).astype(np.uint8)
        glared[160:210, 60:240] = 246
        changed_glare, boxes_glare, _ = photo.pixel_changes(
            base, glared, roi, threshold=35, min_fraction=0.0015,
            scope_mask=scope, before_depth=dep, after_depth=dep,
        )
        self.assertEqual(boxes_glare, [])
        self.assertEqual(int(np.count_nonzero(changed_glare)), 0)

        # 2) Added 3D object (-200mm height + dark box) and flat colored tag -> both detected
        changed_scene = base.copy()
        changed_dep = dep.copy()
        cv2.rectangle(changed_scene, (45, 50), (105, 110), (30, 190, 225), -1)  # flat yellow tag
        cv2.rectangle(changed_scene, (170, 50), (240, 120), (40, 45, 55), -1)   # 3D box
        changed_dep[50:120, 170:240] = 1580
        filtered, boxes, _ = photo.pixel_changes(
            base, changed_scene, roi, threshold=35, min_fraction=0.0015,
            scope_mask=scope, before_depth=dep, after_depth=changed_dep,
        )
        self.assertGreaterEqual(len(boxes), 2)
        self.assertGreater(int(np.count_nonzero(filtered[50:110, 45:105])), 500)
        self.assertGreater(int(np.count_nonzero(filtered[50:120, 170:240])), 800)

    def test_depth_and_same_spot_clip_suppresses_single_side_glare_keeps_removal(self):
        roi = (10, 10, 190, 190)
        changed = np.zeros((200, 200), np.uint8)
        m_static = np.zeros((200, 200), np.uint8); m_static[25:75, 25:75] = 1
        m_removed = np.zeros((200, 200), np.uint8); m_removed[110:160, 110:160] = 1
        changed[25:75, 25:75] = 255
        changed[110:160, 110:160] = 255
        da = np.full((200, 200), 1700, dtype=np.uint16)
        db = da.copy()
        db[110:160, 110:160] = 1920  # 220mm removed object depth step

        item_glare = {'id': 'after_0000', 'mask': m_static, 'box': [25, 25, 75, 75],
                      'center': (50., 50.), 'vector': np.array([1., 0.], np.float32),
                      'same_spot_similarity': 0.94, 'clipped': False}
        item_removed = {'id': 'before_0000', 'mask': m_removed, 'box': [110, 110, 160, 160],
                        'center': (135., 135.), 'vector': np.array([0., 1.], np.float32),
                        'same_spot_similarity': 0.52, 'clipped': False}
        photo._annotate_item_depth_stats(item_glare, da, db)
        photo._annotate_item_depth_stats(item_removed, da, db)
        self.assertTrue(item_glare['depth_static'])
        self.assertFalse(item_removed['depth_static'])

        res = pm.match([item_removed], [item_glare], changed, roi)
        self.assertEqual([c['kind'] for c in res['changes']], ['疑似移除'])
        self.assertEqual(res['changes'][0]['before_id'], 'before_0000')
        self.assertGreaterEqual(res['changes'][0]['depth_diff_mm'], 200.0)
        self.assertTrue(any('同位置深度与视觉特征一致' in u['reason'] for u in res['uncertainties']))


if __name__ == "__main__":
    unittest.main()
