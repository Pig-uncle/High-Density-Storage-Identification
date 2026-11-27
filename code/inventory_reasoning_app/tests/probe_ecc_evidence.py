"""Check feature support for prior accepted ECC matrices and wrong-location pairs."""
import json,sys
from pathlib import Path
import cv2,numpy as np
APP=Path(__file__).resolve().parents[1];ROOT=APP.parents[1];sys.path.insert(0,str(APP))
import photo_change as p

def evidence(a,b,roi,warp):
    h,w=a.shape[:2];scale=min(1.,1000/max(h,w));size=(round(w*scale),round(h*scale))
    a=cv2.cvtColor(cv2.resize(a,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    b=cv2.cvtColor(cv2.resize(b,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    mask=np.full(a.shape,255,np.uint8);x1,y1,x2,y2=p.roi_pixels(roi,a.shape);mask[y1:y2,x1:x2]=0
    sift=cv2.SIFT_create(nfeatures=4500,contrastThreshold=.025)
    ka,da=sift.detectAndCompute(a,mask);kb,db=sift.detectAndCompute(b,None)
    good=[m for pair in cv2.BFMatcher().knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.74*n.distance]
    src=np.float32([ka[m.queryIdx].pt for m in good]);dst=np.float32([kb[m.trainIdx].pt for m in good])
    warp=np.asarray(warp,dtype=float).copy();warp[:,2]*=scale
    pred=cv2.transform(src[:,None,:],warp)[:,0,:];idx=np.linalg.norm(pred-dst,axis=1)<5
    hull=cv2.convexHull(src[idx]) if idx.sum()>=3 else None
    return int(idx.sum()),len(good),round(cv2.contourArea(hull)/(size[0]*size[1]),3) if hull is not None else 0

rows=json.loads((ROOT/'outputs/real_photo_acceptance_20261110/results.json').read_text(encoding='utf-8'))
for r in rows:
    if not r.get('model_record'):continue
    result=json.loads((ROOT/'outputs/real_photo_acceptance_20261110/model_runs'/r['model_record']/'result.json').read_text(encoding='utf-8'))
    a,_=p.reference_bytes(r['location']);b=(ROOT/r['new_image']).read_bytes()
    print(r['location'],evidence(p.read_image_bytes(a),p.read_image_bytes(b),p.presets()[r['location']]['roi'],result['warp']))
for old,new in [('2.1.1','2.1.2'),('2.2.1','2.2.2')]:
    a,_=p.reference_bytes(old);b,_=p.reference_bytes(new);a=p.read_image_bytes(a);b=p.read_image_bytes(b)
    try: _,warp,_=p._align_ecc(a,b,p.presets()[old]['roi']);print('negative',old,new,evidence(a,b,p.presets()[old]['roi'],warp))
    except p.Unreliable as e: print('negative',old,new,str(e))
