import sys
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path[:0] = [str(APP),str(APP.parent/'inventory_count_app')]
import web_app
import photo_change
from run_text_prompt_count import build_text_catalog
from backend_presence_test import mock_inventory_for_location


class LatestWorkbookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=ROOT/'data/密集库1-8库.xlsx'
        cls.catalog=build_text_catalog(cls.path,'Sheet2')

    def test_defaults_and_source_counts(self):
        self.assertEqual(web_app.DEFAULT_CONFIG['catalog_xlsx'],'data/密集库1-8库.xlsx')
        self.assertEqual(len(self.catalog.items),184)
        self.assertEqual(len(self.catalog.image_map),56)
        self.assertEqual(len(set(i.location for i in self.catalog.items)),50)

    def test_second_layer_item_and_exact_image_mapping(self):
        for location,cell in [('2.1.1','E2'),('2.2.1','E25'),('3.2.1','E51'),('6.2.4','E137')]:
            _, source=photo_change.reference_bytes(location)
            self.assertEqual(source['cell'],cell)
        items=mock_inventory_for_location(self.catalog,'3.2.1')['items']
        self.assertTrue(items)
        self.assertTrue(all(i.location=='3.2.1' and 'E51' in i.photo_cells for i in self.catalog.items if i.location=='3.2.1'))
        with self.assertRaises(ValueError): mock_inventory_for_location(self.catalog,'8.2.1')


if __name__=='__main__': unittest.main()
