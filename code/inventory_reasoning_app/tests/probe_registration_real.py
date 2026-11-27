"""Read-only SIFT/RANSAC registration probe; never changes production thresholds."""
import json
import math
import sys
from pathlib import Path
import cv2
import numpy as np

APP=Path(__file__).resolve().parents[1]; ROOT=APP.parents[1]
sys.path.insert(0,str(APP))
import photo_change as p
previous=ROOT/'outputs/real_photo_acceptance_20261110/results.json'
out=ROOT/'outputs/registration_probe_20261111'
out.mkdir(parents=True,exist_ok=True)


def probe(before,after,roi):
    h,w=before.shape[:2]
    ratio=(w/h)/(after.shape[1]/after.shape[0])
    if abs(ratio-1)>.04: return {'failure':'aspect'}
    scale=min(1,1000/max(h,w)); size=(round(w*scale),round(h*scale))
    a=cv2.resize(before,size,interpolation=cv2.INTER_AREA)
    b=cv2.resize(after,size,interpolation=cv2.INTER_AREA)
    ga=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);gb=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    mask=np.full(ga.shape,255,np.uint8);x1,y1,x2,y2=p.roi_pixels(roi,ga.shape);mask[y1:y2,x1:x2]=0
    sift=cv2.SIFT_create(nfeatures=4500,contrastThreshold=.025)
    ka,da=sift.detectAndCompute(ga,mask);kb,db=sift.detectAndCompute(gb,None)
    if da is None or db is None: return {'failure':'no_features'}
    matches=cv2.BFMatcher().knnMatch(da,db,k=2)
    good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<.74*n.distance]
    if len(good)<6:return {'failure':'few_matches','matches':len(good)}
    src=np.float32([ka[m.queryIdx].pt for m in good]);dst=np.float32([kb[m.trainIdx].pt for m in good])
    warp,selected=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3.0,maxIters=3000,confidence=.995,refineIters=20)
    if warp is None:return {'failure':'no_transform','matches':len(good)}
    ix=selected.reshape(-1).astype(bool); aligned=cv2.warpAffine(b,warp,size,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    predictions=cv2.transform(src[ix,None,:],warp)[:,0,:]; residual=np.linalg.norm(predictions-dst[ix],axis=1)
    hull=cv2.convexHull(src[ix]).astype('float32');coverage=cv2.contourArea(hull)/(size[0]*size[1]) if len(hull)>=3 else 0
    cx,cy=size[0]/2,size[1]/2; px=warp[0,0]*cx+warp[0,1]*cy+warp[0,2];py=warp[1,0]*cx+warp[1,1]*cy+warp[1,2]
    deg=math.degrees(math.atan2(warp[1,0],warp[0,0])); zoom=math.hypot(warp[0,0],warp[1,0])
    edgea=cv2.Canny(ga,60,150); edgeb=cv2.Canny(cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY),60,150)
    dt=cv2.distanceTransform(255-edgeb,cv2.DIST_L2,3)
    selection=(edgea>0)&(mask>0)
    agreement=float((dt[selection]<3).mean()) if selection.any() else 0
    direct_ecc=float(cv2.computeECC(ga,cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY),mask))
    ecc_info={}
    try:
        ecc, refined=cv2.findTransformECC(ga,gb,warp.astype('float32'),cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,120,1e-6),mask,5)
        predicted=cv2.transform(src[ix,None,:],refined)[:,0,:]
        refined_error=float(np.median(np.linalg.norm(predicted-dst[ix],axis=1)))
        ecc_info={'refined_ecc':round(float(ecc),3),'refined_feature_error':round(refined_error,2),'refined_warp':refined.tolist()}
    except cv2.error:
        ecc_info={'refined_ecc':None}
    compare=np.concatenate([a,aligned],axis=1)
    return {'matches':len(good),'inliers':int(ix.sum()),'inlier_fraction':round(float(ix.mean()),3),
        'coverage':round(coverage,3),'median_px':round(float(np.median(residual)),2),'edge_agreement':round(agreement,3),'direct_ecc':round(direct_ecc,3),
        'rotation':round(deg,2),'scale':round(zoom,3),'center_dx':round(float((px-cx)/size[0]),3),'center_dy':round(float((py-cy)/size[1]),3),
        'warp':warp.tolist(),**ecc_info,'image':compare}


def main():
    rows=json.loads(previous.read_text(encoding='utf-8'))
    selected=[r for r in rows if r['location'].split('.')[1]=='2' and r.get('reference')]
    output=[]
    for r in selected:
        loc=r['location'];before,_=p.reference_bytes(loc);after=(ROOT/r['new_image']).read_bytes()
        res=probe(p.read_image_bytes(before),p.read_image_bytes(after),p.presets()[loc]['roi'])
        image=res.pop('image',None)
        if image is not None: p.save_image(out/f'{loc}.png',image)
        record={'location':loc,'old_status':r['status'],**res};output.append(record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        (out/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    for old,new in [('2.1.1','2.1.2'),('2.2.1','2.2.2'),('3.2.2','3.2.3'),('7.2.2','7.2.3'),('4.2.1','4.2.2')]:
        a,_=p.reference_bytes(old); b,_=p.reference_bytes(new)
        res=probe(p.read_image_bytes(a),p.read_image_bytes(b),p.presets()[old]['roi']);res.pop('image',None)
        record={'negative_pair':old+' -> '+new,**res};output.append(record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        (out/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
