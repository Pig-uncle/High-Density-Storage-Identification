"""Read-only exploratory alignment on 6.2.3, no model inference."""
import sys
from pathlib import Path
import cv2
import numpy as np
APP=Path(__file__).resolve().parents[1]
ROOT=APP.parents[1]
sys.path.insert(0,str(APP))
import photo_change as p

old=p.read_image_bytes((ROOT/'test/2026-11-10_相机/6.2.3.png').read_bytes())
new=p.read_image_bytes((ROOT/'test/2026-11-11_相机/6.2.3.png').read_bytes())
h,w=old.shape[:2]; scale=800/max(h,w); size=(round(w*scale),round(h*scale))
a=cv2.cvtColor(cv2.resize(old,size),cv2.COLOR_BGR2GRAY)
b=cv2.cvtColor(cv2.resize(new,size),cv2.COLOR_BGR2GRAY)
mask=np.full(a.shape,255,np.uint8)
x1,y1,x2,y2=p.roi_pixels(p.presets()['6.2.3']['roi'],a.shape);mask[y1:y2,x1:x2]=0
for mode in ('clahe','equalize'):
    if mode=='clahe':
        clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8));aa=clahe.apply(a);bb=clahe.apply(b)
    else:aa=cv2.equalizeHist(a);bb=cv2.equalizeHist(b)
    try:
        score,m=cv2.findTransformECC(aa,bb,np.eye(2,3,dtype=np.float32),cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,150,1e-6),mask,5)
        print(mode,'score',round(score,4),'warp',m.tolist(),flush=True)
    except cv2.error as e:print(mode,'failed',str(e).splitlines()[-1],flush=True)
