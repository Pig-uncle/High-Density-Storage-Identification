"""Reproducible synthetic edits to one existing photo; not real-scene accuracy."""
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import requests

APP=Path(__file__).resolve().parents[1]
ROOT=APP.parents[1]
sys.path.insert(0,str(APP))
import photo_change as p

out=ROOT/'outputs/photo_change_acceptance'
out.mkdir(parents=True,exist_ok=True)
source=ROOT/'test/2.1.1.png'
im=p.read_image_bytes(source.read_bytes())
# Copy an existing section of the visible coil as a deliberately artificial cutout.
# Inpainting is used to simulate removal; these are not natural photo pairs.
x1,y1,x2,y2=600,720,790,910
dx,dy=340,0
mask=np.zeros(im.shape[:2],np.uint8); mask[y1:y2,x1:x2]=255
removed=cv2.inpaint(im,mask,9,cv2.INPAINT_TELEA)
added=im.copy(); added[y1+dy:y2+dy,x1+dx:x2+dx]=im[y1:y2,x1:x2]
moved=removed.copy(); moved[y1+dy:y2+dy,x1+dx:x2+dx]=im[y1:y2,x1:x2]
blur=cv2.GaussianBlur(im,(101,101),35)
wrong=im[:,:400]
cases={'added':added,'removed':removed,'moved':moved,'blurred':blur,'wrong_aspect':wrong}
params={'min_ecc':.85,'pixel_threshold':35,'min_change_fraction':.0015,'similarity':.8,'movement':.04}
config={'sam3_long_side':768}
results={}
for name,img in cases.items():
    path=out/f'synthetic_{name}.png'; p.save_image(path,img)
    start=time.time()
    with source.open('rb') as a,path.open('rb') as b:
        response=requests.post('http://127.0.0.1:7866/api/photo-change/compare',
            data={'location':'2.1.1','confirmed':'true','parameters':json.dumps(params),'config':json.dumps(config)},
            files={'before_file':('before.png',a,'image/png'),'after_file':('after.png',b,'image/png')},timeout=600)
    response.raise_for_status(); result=response.json()
    results[name]={'status':result['status'],'message':result['message'],'kinds':[c['kind'] for c in result['changes']],
                   'candidate_counts':result.get('candidate_counts'),'seconds':round(time.time()-start,2),'record_id':result['id']}
    print(name,json.dumps(results[name],ensure_ascii=False),flush=True)
    (out/'synthetic_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    if name in ('blurred','wrong_aspect') and result['status'] != 'unreliable':
        raise AssertionError(f'{name} must be unreliable')
