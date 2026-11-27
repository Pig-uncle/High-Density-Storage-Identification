"""Disposable local UI service for registration acceptance; does not touch 7860."""
import sys
from pathlib import Path
APP=Path(__file__).resolve().parents[1];ROOT=APP.parents[1]
sys.path.insert(0,str(APP))
import uvicorn
import web_app
import photo_change
web_app.CONFIG_PATH=ROOT/'outputs/registration_acceptance_20261111/no_config.json'
web_app.DEFAULT_CONFIG['output_dir']='outputs/registration_acceptance_20261111/ui_output'
web_app.DEFAULT_CONFIG['preload_qwen_on_startup']=False
web_app.DEFAULT_CONFIG['preload_sam_on_startup']=False
photo_change.RECORDS=ROOT/'outputs/registration_acceptance_20261111/ui_records'
uvicorn.run(web_app.app,host='127.0.0.1',port=7866,log_level='warning')
