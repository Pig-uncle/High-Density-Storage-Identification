import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend_inventory_test import match_crops, resolve_backend_items, validate_threshold
from mobileclip_classifier import MobileCLIPClassifier
from run_text_prompt_count import TextCatalog, TextCatalogItem


def item(name, spec, row):
    return TextCatalogItem(f"test-{row}", row, name, name, spec, [])


class BackendInventoryMatchTests(unittest.TestCase):
    def setUp(self):
        self.items = [item("扳手", "10mm", 1), item("扳手", "12mm", 2), item("大锤", "", 3)]
        self.catalog = TextCatalog(self.items, {
            "扳手": self.items[:2], "大锤": self.items[2:],
        }, {})
        self.engine = MobileCLIPClassifier.__new__(MobileCLIPClassifier)
        self.engine.iv = np.zeros((3, 2))
        self.engine.tv = np.array([[0.8, 0.6], [0.6, 0.8], [1.0, 0.0]])
        self.engine.has_image = np.array([False, False, False])
        self.engine.records = [
            {"name": x.name, "spec": x.spec, "prototype_source": "text_only_missing_reference"}
            for x in self.items
        ]
        self.engine.image_vector = lambda _: np.array([1.0, 0.0])
        self.temp = tempfile.TemporaryDirectory()
        self.crop = Path(self.temp.name) / "crop.png"
        self.crop.touch()
        self.addCleanup(self.temp.cleanup)

    def test_backend_subset_is_applied_before_topk(self):
        allowed = resolve_backend_items({"items": [{"name": "扳手", "spec": "10mm"}]}, self.catalog)
        results = match_crops(self.engine, [("1", self.crop)], allowed, .7)
        # The non-backend hammer has higher similarity (1.0), and must not win.
        self.assertEqual([r["name"] for r in results], ["扳手"])
        self.assertEqual(results[0]["prototype_spec_candidate"], "10mm")
        self.assertFalse(results[0]["spec_confirmed"])
        self.assertTrue(results[0]["needs_review"])
        self.assertEqual(results[0]["prototype_source"], "text_only_missing_reference")

    def test_threshold_boundary_and_no_unknown_feedback(self):
        allowed = resolve_backend_items({"items": [{"name": "扳手", "spec": "10mm"}]}, self.catalog)
        exact = self.engine.rank(self.crop, allowed_keys=allowed)["fusion"][0]["fusion_score"]
        self.assertEqual(len(match_crops(self.engine, [("1", self.crop)], allowed, exact)), 1)
        self.assertEqual(match_crops(self.engine, [("1", self.crop)], allowed, exact + 1e-5), [])

    def test_empty_backend_does_not_call_model(self):
        self.engine.image_vector = lambda _: self.fail("empty backend must not run inference")
        allowed = resolve_backend_items({"items": []}, self.catalog)
        self.assertEqual(match_crops(self.engine, [("1", self.crop)], allowed, .25), [])
        self.assertEqual(self.engine.rank(self.crop, allowed_keys=set())["fusion"], [])

    def test_unmapped_backend_fails_closed(self):
        for value in ({"items": [{"name": "不存在"}]},
                      {"items": [{"name": "扳手", "spec": "5mm"}]},
                      {"items": [{}]}, {}, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_backend_items(value, self.catalog)

    def test_missing_spec_expands_only_same_name_without_confirming_size(self):
        allowed = resolve_backend_items({"items": [{"name": "扳手", "item_id": "A"}]}, self.catalog)
        self.assertEqual(set(allowed), {("扳手", "10mm"), ("扳手", "12mm")})
        result = match_crops(self.engine, [("1", self.crop)], allowed, 0)[0]
        self.assertIsNone(result["backend_items"][0]["spec"])
        self.assertFalse(result["spec_confirmed"])

    def test_invalid_threshold_and_missing_crop_are_errors(self):
        for threshold in (float("nan"), float("inf"), -1.1, 1.1):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                validate_threshold(threshold)
        allowed = resolve_backend_items({"items": [{"name": "扳手"}]}, self.catalog)
        with self.assertRaises(FileNotFoundError):
            match_crops(self.engine, [("1", self.crop.parent / "missing")], allowed, .25)


if __name__ == "__main__":
    unittest.main()
