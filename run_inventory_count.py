from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
APP_ROOT = ROOT / "code" / "inventory_count_app"

os.environ.setdefault("INVENTORY_REPO_ROOT", str(ROOT))
sys.path.insert(0, str(APP_ROOT))

runpy.run_path(str(APP_ROOT / "run_inventory_count.py"), run_name="__main__")
