"""Regression checks for the SAM preset and adjustable area settings."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import web_app as web


class SamWebUiDefaultTests(unittest.TestCase):
    def test_default_front_and_back_are_consistent(self):
        html = (APP / "web/static/index.html").read_text(encoding="utf-8")
        match = re.search(r'default:\s*\[([^\]]*)\]', html)
        self.assertIsNotNone(match)
        prompts = re.findall(r'"([^"]+)"', match.group(1))
        self.assertEqual(prompts, ["equipment", "package"])
        self.assertEqual(web.DEFAULT_CONFIG["sam3_prompts"], ",".join(prompts))
        self.assertEqual(web.DEFAULT_CONFIG["min_area_ratio"], .002)
        self.assertIn('option value="legacy"', html)
        self.assertIn('legacy: ["tool", "industrial tool"', html)
        self.assertRegex(html, r'id="minArea"[^>]*step="0\.0001"')

    def test_saved_custom_settings_override_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({"sam3_prompts": "hammer", "min_area_ratio": .0005}), encoding="utf-8")
            with patch.object(web, "CONFIG_PATH", config):
                loaded = web.load_config()
        self.assertEqual(loaded["sam3_prompts"], "hammer")
        self.assertEqual(loaded["min_area_ratio"], .0005)

    def test_area_can_be_manually_adjusted_including_zero(self):
        with patch.object(web.SESSION, "config", dict(web.DEFAULT_CONFIG)):
            for value in (0.0, .0005, .002, .005):
                args = web.args_from_config({"min_area_ratio": value}, Path("."))
                self.assertEqual(args.min_area_ratio, value)

    def test_missing_config_uses_new_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(web, "CONFIG_PATH", Path(directory) / "missing.json"):
                cfg = web.load_config()
        self.assertEqual(cfg["sam3_prompts"], "equipment,package")
        self.assertEqual(cfg["min_area_ratio"], .002)

    def test_photo_change_default_1118_dirs_match_config(self):
        self.assertEqual(web.DEFAULT_CONFIG["change_before_dir"], "test/2026-11-18-1_相机")
        self.assertEqual(web.DEFAULT_CONFIG["change_after_dir"], "test/2026-11-18-2_相机")
        cfg_file = json.loads((APP / "webui_config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_file["change_before_dir"], "test/2026-11-18-1_相机")
        self.assertEqual(cfg_file["change_after_dir"], "test/2026-11-18-2_相机")


if __name__ == "__main__":
    unittest.main()
