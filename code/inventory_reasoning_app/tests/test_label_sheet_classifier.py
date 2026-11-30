from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from mobileclip_classifier import (
    LabelPrototypeIndex,
    diff_category_counts,
    load_labeling_sheet,
    summarize_category_counts,
)


class LabelSheetClassifierTests(unittest.TestCase):
    def test_load_labeling_sheet_skips_blank_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            crops = tmp_path / "crops_white"
            crops.mkdir()
            for sid in ("2.1.1_01", "2.1.1_02", "2.1.1_03", "2.1.1_04"):
                Image.new("RGB", (32, 32), (255, 255, 255)).save(crops / f"{sid}.png")

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "待标注物品"
            ws.append(["样本ID", "库位", "框号", "类别名称(请填写)", "规格型号(选填)", "是否有效", "白底图路径"])
            ws.append(["2.1.1_01", "2.1.1", "#01", "切割片", "", "有效", "crops_white/2.1.1_01.png"])
            ws.append(["2.1.1_02", "2.1.1", "#02", "", "", "有效", "crops_white/2.1.1_02.png"])  # blank -> skip
            ws.append(["2.1.1_03", "2.1.1", "#03", "千斤顶", "", "误检", "crops_white/2.1.1_03.png"])  # invalid -> skip
            ws.append(["2.1.1_04", "2.1.1", "#04", "千斤顶", "5T", "有效", "crops_white/2.1.1_04.png"])
            xlsx = tmp_path / "labeling_sheet.xlsx"
            wb.save(xlsx)

            loaded = load_labeling_sheet(xlsx, crops)
            self.assertEqual(loaded["stats"]["total_rows"], 4)
            self.assertEqual(loaded["stats"]["valid_labeled_rows"], 2)
            self.assertEqual(loaded["stats"]["blank_rows"], 1)
            self.assertEqual(loaded["stats"]["invalid_rows"], 1)
            self.assertEqual(loaded["stats"]["category_count"], 2)
            self.assertEqual([s["name"] for s in loaded["samples"]], ["切割片", "千斤顶"])

    def test_prototype_index_topk_location_boost_and_low_conf(self):
        samples = [
            {"sample_id": "2.1.1_01", "location": "2.1.1", "name": "切割片", "spec": "", "image_path": "a.png"},
            {"sample_id": "2.1.1_02", "location": "2.1.1", "name": "切割片", "spec": "", "image_path": "b.png"},
            {"sample_id": "3.1.1_01", "location": "3.1.1", "name": "千斤顶", "spec": "", "image_path": "c.png"},
        ]
        vecs = np.array([
            [1.0, 0.0, 0.0],
            [0.99, 0.05, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float32)
        index = LabelPrototypeIndex(samples, vecs)

        # Query 1: strong match to 切割片 at same location 2.1.1
        # Query 2: orthogonal low-similarity vector -> still forced to Top-1, flagged low_confidence=True
        # Query 3: nearly tied between 切割片 and 千斤顶 -> location 3.1.1 gentle boost picks 千斤顶
        queries = np.array([
            [0.99, 0.1, 0.0],
            [0.0, 0.0, 1.0],
            [0.71, 0.70, 0.0],
        ], dtype=np.float32)

        preds = index.classify_vectors(queries, location="2.1.1", location_boost=0.05, low_conf_threshold=0.72)
        self.assertEqual(preds[0]["name"], "切割片")
        self.assertFalse(preds[0]["low_confidence"])
        self.assertTrue(preds[0]["same_location"])

        self.assertIn(preds[1]["name"], {"切割片", "千斤顶"})  # always assigns Top-1
        self.assertTrue(preds[1]["low_confidence"])

        preds_loc3 = index.classify_vectors(queries[2:3], location="3.1.1", location_boost=0.05, low_conf_threshold=0.72)
        self.assertEqual(preds_loc3[0]["name"], "千斤顶")
        self.assertTrue(preds_loc3[0]["same_location"])

    def test_local_first_blocks_noisy_foreign_but_allows_strong_foreign_escape(self):
        samples = [
            {"sample_id": "4.2.4_01", "location": "4.2.4", "name": "磨片", "spec": "", "image_path": "a.png"},
            {"sample_id": "2.1.1_01", "location": "2.1.1", "name": "防毒面具", "spec": "", "image_path": "b.png"},
        ]
        vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        index = LabelPrototypeIndex(samples, vecs)

        # Case 1: query has 0.78 similarity to local 磨片 and 0.87 to foreign 防毒面具 -> stays local 磨片
        q_local = np.array([[0.78, 0.87, 0.0]], dtype=np.float32)
        q_local /= np.linalg.norm(q_local)
        p1 = index.classify_vectors(q_local, location="4.2.4")[0]
        # Wait: normalized [0.78, 0.87] has dot 0.668 with local and 0.745 with foreign (foreign < 0.92 -> stays local!)
        self.assertEqual(p1["name"], "磨片")
        self.assertFalse(p1["foreign_location_escape"])

        # Case 2: query is clearly a foreign 防毒面具 (0.99 to foreign, 0.14 to local) -> escapes to 防毒面具
        q_foreign = np.array([[0.14, 0.99, 0.0]], dtype=np.float32)
        q_foreign /= np.linalg.norm(q_foreign)
        p2 = index.classify_vectors(q_foreign, location="4.2.4")[0]
        self.assertEqual(p2["name"], "防毒面具")
        self.assertTrue(p2["foreign_location_escape"])

    def test_summarize_and_diff_category_counts(self):
        before_items = [
            {"category_name": "切割片", "category_low_confidence": False, "category_visual_score": 0.91},
            {"category_name": "切割片", "category_low_confidence": True, "category_visual_score": 0.65},
            {"category_name": "千斤顶", "category_low_confidence": False, "category_visual_score": 0.88},
        ]
        after_items = [
            {"category_name": "切割片", "category_low_confidence": False, "category_visual_score": 0.90},
            {"category_name": "千斤顶", "category_low_confidence": False, "category_visual_score": 0.87},
            {"category_name": "钢丝轮", "category_low_confidence": False, "category_visual_score": 0.85},
        ]
        bs = summarize_category_counts(before_items, name_key="category_name", low_conf_key="category_low_confidence", score_key="category_visual_score")
        as_ = summarize_category_counts(after_items, name_key="category_name", low_conf_key="category_low_confidence", score_key="category_visual_score")
        self.assertEqual(bs["total_items"], 3)
        self.assertEqual(bs["low_confidence_total"], 1)
        diffs = diff_category_counts(bs, as_)
        by_name = {d["name"]: d for d in diffs}
        self.assertEqual(by_name["切割片"]["delta"], -1)
        self.assertEqual(by_name["千斤顶"]["delta"], 0)
        self.assertEqual(by_name["钢丝轮"]["delta"], +1)


if __name__ == "__main__":
    unittest.main()
