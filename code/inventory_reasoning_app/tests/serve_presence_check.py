"""Run a disposable isolated WebUI for local integration checks on port 7865."""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))
import uvicorn
import web_app

web_app.CONFIG_PATH = ROOT / "outputs/presence_mode_check/nonexistent_test_config.json"
web_app.DEFAULT_CONFIG["output_dir"] = "outputs/presence_mode_check/server_output"
web_app.DEFAULT_CONFIG["preload_qwen_on_startup"] = False
web_app.DEFAULT_CONFIG["preload_sam_on_startup"] = False
uvicorn.run(web_app.app, host="127.0.0.1", port=7865, log_level="warning")
