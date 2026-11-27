from pathlib import Path
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))

import web_app
from catalog_photos import embedded_cell_images
from mobileclip_classifier import prototype_records
from run_text_prompt_count import build_text_catalog, write_workbook
from openpyxl import load_workbook


class InventoryWorkbookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workbook = ROOT / "data" / "密集库1-8库1层.xlsx"
        cls.catalog = build_text_catalog(cls.workbook, "Sheet2")

    def test_source_rows_and_location_photos(self):
        self.assertEqual((len(self.catalog.items), len(self.catalog.names)), (168, 140))
        self.assertEqual(len(self.catalog.image_map), 28)
        first, second = self.catalog.items[:2]
        self.assertEqual((first.row, first.name, first.spec, first.inventory_quantity, first.location),
                         (2, "吊装带", "8T", "1包", "2.1.1"))
        self.assertEqual(first.photo_cells, ["E2"])
        self.assertEqual(second.photo_cells, ["E2"])
        self.assertEqual(self.catalog.image_map["E2"], "xl/media/image1.png")
        with ZipFile(self.workbook) as z:
            self.assertTrue(z.read(self.catalog.image_map["E2"]).startswith(b"\x89PNG\r\n\x1a\n"))

    def test_no_location_photo_as_single_item_prototype(self):
        records = prototype_records(self.catalog)
        self.assertTrue(records)
        self.assertTrue(all(not r["images"] for r in records))
        self.assertTrue(all("location_photos_not_item_prototypes" in r["warnings"] for r in records))
        self.assertTrue(any(any(w.startswith("chinese_text_unvalidated:") for w in r["warnings"]) for r in records))

    def test_same_name_does_not_silently_confirm_spec_or_location(self):
        rows = [{"name": "吊装带", "spec": "8T", "status": "auto_spec",
                 "needs_review": False, "classification_confirmed": True}]
        web_app.attach_catalog_candidates(rows, self.catalog)
        self.assertTrue(rows[0]["catalog_candidates"])
        self.assertIn("location", rows[0]["catalog_candidates"][0])
        self.assertNotIn("confirmed", rows[0]["catalog_candidates"][0])
        self.assertTrue(rows[0]["needs_review"])
        self.assertFalse(rows[0]["classification_confirmed"])
        self.assertEqual(rows[0]["status"], "name_review_required")

    def test_cell_image_route_only_exposes_indexed_cells(self):
        with patch.object(web_app.SESSION, "catalog", self.catalog):
            self.assertEqual(web_app.api_catalog_photo("E2").media_type, "image/png")
            with self.assertRaises(web_app.HTTPException) as error:
                web_app.api_catalog_photo("A2")
            self.assertEqual(error.exception.status_code, 404)

    def test_changed_workbook_signature_blocks_stale_photo(self):
        with patch.object(web_app.SESSION, "catalog", self.catalog), patch.object(
            self.catalog, "source_signature", (-1, -1)
        ):
            with self.assertRaises(web_app.HTTPException) as error:
                web_app.api_catalog_photo("E2")
            self.assertEqual(error.exception.status_code, 409)

    def test_relocated_source_and_project_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "data" / self.workbook.name
            dest.parent.mkdir()
            shutil.copy2(self.workbook, dest)
            with patch.dict(os.environ, {"INVENTORY_REPO_ROOT": tmp}):
                self.assertEqual(web_app.project_path("data/" + self.workbook.name), dest)
                self.assertEqual(web_app.portable_path(dest), "data/" + self.workbook.name)
                relocated = build_text_catalog(web_app.project_path("data/" + self.workbook.name), "Sheet2")
                self.assertEqual(relocated.image_map, self.catalog.image_map)
                self.assertEqual(relocated.items[1].photo_cells, ["E2"])

    def test_missing_sheet_does_not_fall_back_silently(self):
        with self.assertRaises(ValueError):
            embedded_cell_images(self.workbook, "not-a-sheet")

    def test_export_includes_source_rows_locations_and_quantities(self):
        row = {"name": "吊装带", "spec": "8T", "status": "auto_spec",
               "count_included": True, "name_confidence": .9, "spec_confidence": .5}
        web_app.attach_catalog_candidates([row], self.catalog)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "result.xlsx"
            write_workbook(output, [row], self.catalog)
            wb = load_workbook(output, read_only=True, data_only=True)
            self.assertIn("catalog_candidates", [cell.value for cell in wb["照片明细"][1]])
            self.assertEqual([cell.value for cell in wb["文字目录"][2]][6:8], ["2.1.1", "1包"])
            wb.close()


if __name__ == "__main__":
    unittest.main()
