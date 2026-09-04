import unittest

from inventory_count.specs import choose_spec, normalize_spec_tokens, score_spec_from_ocr


class SpecTests(unittest.TestCase):
    def test_extracts_size_and_material_tokens(self):
        tokens = normalize_spec_tokens("防爆镐头,418mm×240mm×1040mm,铍青铜,防爆")
        self.assertIn("418mmx240mmx1040mm", tokens)
        self.assertIn("铍青铜", tokens)
        self.assertIn("防爆", tokens)

    def test_ocr_scores_matching_spec(self):
        score, matched = score_spec_from_ocr("八角锤,塑料纤维柄,8lb", "SATA 8LB fiberglass handle")
        self.assertGreater(score, 0)
        self.assertIn("8lb", matched)

    def test_ambiguous_margin(self):
        choice = choose_spec([("8P", 0.7, ["8p"]), ("10P", 0.68, ["10p"])], 0.62, 0.08)
        self.assertEqual(choice.status, "ambiguous_spec")


if __name__ == "__main__":
    unittest.main()
