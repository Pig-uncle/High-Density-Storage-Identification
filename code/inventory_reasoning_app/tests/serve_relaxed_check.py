"""Disposable local service for the low-light continuation UI."""
import sys
from pathlib import Path
APP=Path(__file__).resolve().parents[1]
ROOT=APP.parents[1]
sys.path.insert(0,str(APP))
import uvicorn
import web_app
import photo_change
import photo_change_cache

OUT=ROOT/'outputs/nov11_photo_relaxed_acceptance'
web_app.CONFIG_PATH=OUT/'ui_no_config.json'
web_app.DEFAULT_CONFIG['preload_qwen_on_startup']=False
web_app.DEFAULT_CONFIG['preload_sam_on_startup']=False
photo_change.RECORDS=OUT/'runs'
photo_change_cache.CACHE_ROOT=OUT/'reference_cache'
uvicorn.run(web_app.app,host='127.0.0.1',port=7867,log_level='warning')
