import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend_presence_test import backend_items, match_each_item, validate_source_location
from run_text_prompt_count import TextCatalog, TextCatalogItem


class Engine:
    def text_vector(self, texts):
        return {"吊装带": np.array([1., 0.]), "滑轮": np.array([0., 1.]),
                "卸扣": np.array([.8, .6])}[texts[0]]

    def image_vector(self, path):
        return {"one": np.array([1., 0.]), "two": np.array([0., 1.])}[Path(path).name]


class BackendPresenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.crops = [(name, Path(self.temp.name) / name) for name in ("one", "two")]
        for _, path in self.crops:
            path.touch()
        self.items = backend_items({"location": "2.1.1", "items": [
            {"name": "吊装带", "spec": "8T"}, {"name": "滑轮"}, {"name": "卸扣"}]})

    def test_each_item_uses_all_crops_and_preserves_backend_order(self):
        result = match_each_item(Engine(), self.crops, self.items, .8)
        self.assertEqual([x["name"] for x in result], ["吊装带", "滑轮", "卸扣"])
        self.assertEqual([x["status"] for x in result], ["candidate_found"]*3)
        self.assertEqual([x["evidence_candidate_id"] for x in result], ["one", "two", "one"])
        self.assertTrue(result[0]["shared_evidence"])
        self.assertTrue(result[2]["shared_evidence"])
        self.assertFalse(result[1]["shared_evidence"])
        self.assertTrue(all(x["needs_review"] and not x["spec_confirmed"] for x in result))

    def test_below_threshold_is_not_detected_not_absence(self):
        result = match_each_item(Engine(), self.crops, self.items, .9)
        self.assertEqual(result[2]["status"], "not_detected")
        self.assertIsNone(result[2]["evidence_candidate_id"])
        self.assertEqual(result[2]["best_candidate_id"], "one")
        self.assertAlmostEqual(result[2]["best_similarity"], .8)

    def test_no_candidates_and_empty_backend(self):
        result = match_each_item(None, [], self.items, .25)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(x["status"] == "not_detected" and x["best_similarity"] is None for x in result))
        self.assertEqual(match_each_item(None, [], [], .25), [])

    def test_invalid_backend_threshold_and_duplicate_ids(self):
        for payload in ({}, {"items": [{"name": ""}]}, {"items": [{"name": "吊装带", "spec": 8}]}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                backend_items(payload)
        for value in (float("nan"), 1.1, -1.1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                match_each_item(Engine(), self.crops, self.items, value)
        with self.assertRaises(ValueError):
            match_each_item(Engine(), self.crops + [self.crops[0]], self.items, .25)

    def test_backend_location_must_match_source_photo(self):
        row = TextCatalogItem("id", 2, "", "吊装带", "", [], location="2.1.1", photo_cells=["E2"])
        catalog = TextCatalog([row], {"吊装带": [row]}, {})
        validate_source_location({"location": "2.1.1"}, catalog, "E2")
        with self.assertRaises(ValueError):
            validate_source_location({"location": "2.1.2"}, catalog, "E2")
        with self.assertRaises(ValueError):
            validate_source_location({"location": "2.1.1"}, catalog, "E3")


if __name__ == "__main__":
    unittest.main()
