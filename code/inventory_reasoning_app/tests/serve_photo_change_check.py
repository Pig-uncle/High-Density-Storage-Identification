"""Disposable isolated acceptance server. Never changes the active 7860 service."""
import sys
from pathlib import Path
APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))
import uvicorn
import web_app
import photo_change
web_app.CONFIG_PATH = ROOT / 'outputs/photo_change_acceptance/nonexistent_config.json'
web_app.DEFAULT_CONFIG['output_dir'] = 'outputs/photo_change_acceptance/server_output'
web_app.DEFAULT_CONFIG['preload_qwen_on_startup'] = False
web_app.DEFAULT_CONFIG['preload_sam_on_startup'] = False
photo_change.RECORDS = ROOT / 'outputs/photo_change_acceptance/records'
uvicorn.run(web_app.app, host='127.0.0.1', port=7866, log_level='warning')
