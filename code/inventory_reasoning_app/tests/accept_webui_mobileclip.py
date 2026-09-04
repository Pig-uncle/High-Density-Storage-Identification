import json
import time
import urllib.request
import urllib.parse
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/mobileclip_acceptance'
BASE='http://127.0.0.1:7860'
def request(path, data=None, form=False):
    body = (urllib.parse.urlencode(data).encode() if form else json.dumps(data).encode()) if data is not None else None
    req=urllib.request.Request(BASE+path,data=body,headers={'Content-Type':'application/x-www-form-urlencoded' if form else 'application/json'})
    with urllib.request.urlopen(req,timeout=600) as res: return json.load(res)

for attempt in range(30):
    try:
        cfg=request('/api/config')['config']
        break
    except urllib.error.URLError:
        if attempt == 29: raise
        time.sleep(1)
assert cfg['classifier_type']=='qwen' and cfg['qwen_backend']=='transformers'
run_cfg={**cfg,'output_dir':str(OUT/'web_run'),'classifier_type':'mobileclip2','sam3_prompts':'tool','mobileclip_alpha':.5}
request('/api/image/load',{'image_path':str(ROOT/'test/6.jpeg')},form=True)
start=time.perf_counter(); sam=request('/api/sam/run',{'config':run_cfg})
print('SAM_WEB',len(sam['candidates']),flush=True)
assert sam['candidates'] and all(c['raw_crop_url'] for c in sam['candidates'])
assert all(c['crop_path'].endswith('.png') for c in sam['candidates'])
cache=request('/api/mobileclip/prototypes',{'config':run_cfg})
result=request('/api/classify',{'config':run_cfg,'selected_ids':[c['instance_id'] for c in sam['candidates']]})
assert result['rows'] and all(r['classifier_type']=='mobileclip2' for r in result['rows'])
assert all(len(r['top5'])==5 and r['needs_review'] and not r['classification_confirmed'] for r in result['rows'])
(OUT/'web_acceptance.json').write_text(json.dumps({'sam':sam,'cache':cache,'classification':result,'seconds':time.perf_counter()-start,'result':'passed'},ensure_ascii=False,indent=2),encoding='utf-8')
print('WEB_ACCEPTANCE_PASSED',flush=True)
