import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import mobileclip_classifier
import web_app as web
from backend_presence_test import mock_inventory_for_location, verify_image_location
from run_text_prompt_count import Candidate, TextCatalog, TextCatalogItem


class FakeEngine:
    def __init__(self, *args, **kwargs):
        pass

    def text_vector(self, texts):
        return {"吊装带": np.array([1., 0.]), "滑轮": np.array([0., 1.]),
                "卸扣": np.array([.8, .6])}[texts[0]]

    def image_vector(self, path):
        return {"one.png": np.array([1., 0.]), "two.png": np.array([0., 1.])}[Path(path).name]


class WebInventoryPresenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = self.root / "source.png"
        self.image.write_bytes(b"photo-one")
        workbook = self.root / "catalog.xlsx"
        with ZipFile(workbook, "w") as archive:
            archive.writestr("xl/media/one.png", b"photo-one")
            archive.writestr("xl/media/two.png", b"photo-two")
        stat = workbook.stat()
        items = [
            TextCatalogItem("a", 2, "", "吊装带", "8T", [], location="2.1.1", photo_cells=["E2"]),
            TextCatalogItem("b", 3, "", "滑轮", "", [], location="2.1.1", photo_cells=["E2"]),
            TextCatalogItem("c", 4, "", "卸扣", "", [], location="2.1.1", photo_cells=["E2"]),
            TextCatalogItem("d", 5, "", "滑轮", "", [], location="2.1.2", photo_cells=["E5"]),
        ]
        self.catalog = TextCatalog(items, {}, {}, source_path=str(workbook), sheet_name="Sheet2",
            image_map={"E2": "xl/media/one.png", "E5": "xl/media/two.png"},
            source_signature=(stat.st_size, stat.st_mtime_ns))
        self.session = web.SessionState()
        self.session.catalog = self.catalog
        self.session.image_path = self.image
        self.session.sam_image_signature = web.image_signature(self.image)
        self.session.config = {**web.DEFAULT_CONFIG, "output_dir": str(self.root / "output")}
        self.session.candidates = []
        for name in ("one", "two"):
            crop = self.root / f"{name}.png"
            crop.touch()
            self.session.candidates.append(Candidate(self.image, name, "equipment", .9,
                (0, 0, 2, 2), np.ones((2, 2)), .1, crop_path=crop))
        self.mock_session = patch.object(web, "SESSION", self.session)
        self.mock_session.start()
        self.addCleanup(self.mock_session.stop)
        self.engine = patch.object(mobileclip_classifier, "MobileCLIPClassifier", FakeEngine)
        self.engine.start()
        self.addCleanup(self.engine.stop)
        self.clear = patch.object(web, "clear_cuda")
        self.clear.start()
        self.addCleanup(self.clear.stop)

    def payload(self, threshold=.8):
        return web.InventoryPresencePayload(inventory=mock_inventory_for_location(self.catalog, "2.1.1"), threshold=threshold)

    def test_mock_backend_returns_only_location_items(self):
        result = web.api_mock_inventory("2.1.1")
        self.assertEqual(result["source"], "local_mock")
        self.assertEqual([item["name"] for item in result["items"]], ["吊装带", "滑轮", "卸扣"])
        with self.assertRaises(web.HTTPException):
            web.api_mock_inventory("missing")

    def test_item_driven_match_uses_all_crops_and_warns_shared(self):
        result = web.api_match_mock_inventory(self.payload())
        self.assertTrue(result["provenance"]["verified"])
        self.assertEqual(result["candidate_count"], 2)
        self.assertEqual([row["name"] for row in result["items"]], ["吊装带", "滑轮", "卸扣"])
        self.assertEqual([row["status"] for row in result["items"]], ["candidate_found"] * 3)
        self.assertEqual([row["evidence_candidate_number"] for row in result["items"]], [1, 2, 1])
        self.assertTrue(result["items"][0]["shared_evidence"])
        self.assertTrue(result["items"][0]["shared_best_candidate"])
        self.assertTrue(all(row["needs_review"] and not row["spec_confirmed"] for row in result["items"]))
        self.assertFalse(self.session.sam_run_lock.locked())

    def test_lower_score_not_asserted_absent(self):
        result = web.api_match_mock_inventory(self.payload(.9))
        self.assertEqual(result["items"][2]["status"], "not_detected")
        self.assertIsNone(result["items"][2]["evidence_candidate_id"])
        self.assertEqual(result["items"][2]["evidence_candidate_number"], 1)
        self.assertTrue(result["items"][2]["evidence_crop_url"])
        self.assertTrue(result["items"][2]["shared_best_candidate"])
        self.assertAlmostEqual(result["items"][2]["best_similarity"], .8)

    def test_invalid_or_stale_candidates_and_empty_inventory(self):
        self.session.sam_image_signature = None
        with self.assertRaises(web.HTTPException):
            web.api_match_mock_inventory(self.payload())
        self.session.sam_image_signature = web.image_signature(self.image)
        self.image.write_bytes(b"modified-photo")
        with self.assertRaises(web.HTTPException):
            web.api_match_mock_inventory(self.payload())
        with self.assertRaises(web.HTTPException):
            web.api_match_mock_inventory(web.InventoryPresencePayload(inventory={"location": "2.1.1", "items": []}))
        self.assertFalse(self.session.sam_run_lock.locked())

    def test_bad_crop_is_reported_and_zero_valid_rejected(self):
        self.session.candidates[1].asset_error = "invalid mask"
        result = web.api_match_mock_inventory(self.payload())
        self.assertEqual((result["candidate_count"], result["excluded_candidates"]), (1, 1))
        self.session.candidates[0].asset_error = "invalid mask"
        with self.assertRaises(web.HTTPException):
            web.api_match_mock_inventory(self.payload())

    def test_known_wrong_location_rejected_unknown_not_misrepresented(self):
        with self.assertRaises(ValueError):
            verify_image_location(self.catalog, self.image, "2.1.2")
        unknown = self.root / "unknown.png"
        unknown.write_bytes(b"unverified")
        self.assertFalse(verify_image_location(self.catalog, unknown, "2.1.1")["verified"])
        with self.assertRaises(web.HTTPException):
            web.api_match_mock_inventory(web.InventoryPresencePayload(inventory={"location": "2.1.2", "items": [{"name": "滑轮"}]}))

    def test_new_image_resets_old_candidates(self):
        with patch.object(web, "read_image", return_value=np.zeros((2, 2, 3), dtype=np.uint8)):
            coroutine = web.api_image_load(image_path=str(self.image), file=None)
            with self.assertRaises(StopIteration):
                coroutine.send(None)
        self.assertEqual(self.session.candidates, [])
        self.assertIsNone(self.session.sam_image_signature)


if __name__ == "__main__":
    unittest.main()
