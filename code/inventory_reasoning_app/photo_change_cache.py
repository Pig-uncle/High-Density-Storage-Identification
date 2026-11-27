"""Persistent, validated cache of a user-selected reference photo's SAM + CLIP data."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path
import numpy as np

APP=Path(__file__).resolve().parent
ROOT=APP.parents[1]
CACHE_ROOT=ROOT/'.cache/photo_change_refs'
VERSION=3


@lru_cache(maxsize=128)
def _digest_file(name,size,mtime):
    h=hashlib.sha256()
    p=Path(name)
    if size > 4 * 1024 * 1024:
        # Fast content-aware fingerprint for multi-GB weight files:
        # size + mtime_ns + first 64KB + last 64KB (~1ms instead of ~4s).
        h.update(f'fast:{size}:{mtime}:'.encode())
        with p.open('rb') as f:
            h.update(f.read(65536))
            f.seek(max(0, size - 65536))
            h.update(f.read(65536))
        return h.hexdigest()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def file_hash(path):
    path=Path(path);st=path.stat()
    return _digest_file(str(path.resolve()),st.st_size,st.st_mtime_ns)


def fingerprint(data,roi,args,depth_sha256=None):
    sam=Path(args.sam3_model_dir); clip=Path(args.mobileclip_model_dir)/'mobileclip2_s4.pt'
    files=sorted(x for x in sam.rglob('*') if x.is_file() and x.suffix.lower() in ('.safetensors','.bin','.pt','.json','.txt'))
    if not files or not clip.is_file():raise FileNotFoundError('模型文件不存在，不能构建参考缓存')
    versions={}
    for name in ('torch','torchvision','open_clip_torch','transformers','timm','numpy','Pillow','opencv-python','opencv-contrib-python'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='missing'
    settings=('sam3_prompts','sam3_threshold','sam3_mask_threshold','sam3_long_side','min_area_ratio','max_area_ratio','dedupe_iou','dedupe_containment','max_candidates','device')
    metadata={'version':VERSION,'image_sha256':hashlib.sha256(data).hexdigest(),'roi':roi,
              'sam_settings':{k:getattr(args,k) for k in settings},
              'sam_files':[(str(x.relative_to(sam)).replace('\\','/'),file_hash(x)) for x in files],
              'clip_sha256':file_hash(clip),'versions':versions,
              'code':{x:file_hash(APP/x) for x in ('photo_change.py','photo_change_cache.py','photo_change_matching.py','mobileclip_classifier.py','run_text_prompt_count.py')},
              'sam_adapter_sha256':file_hash(APP.parent/'inventory_count_app/sam3_concept_adapter.py')}
    if depth_sha256:
        metadata['depth_sha256']=str(depth_sha256)
        if (APP/'depth_roi.py').is_file():
            metadata['code']['depth_roi.py']=file_hash(APP/'depth_roi.py')
    return hashlib.sha256(json.dumps(metadata,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def load(key,shape):
    path=CACHE_ROOT/(key+'.npz')
    if not path.is_file():return None
    try:
        with np.load(path,allow_pickle=False) as z:
            masks=z['masks'];boxes=z['boxes'];vectors=z['vectors'];scores=z['scores'];ids=z['ids'];clipped=z['clipped'];stored=str(z['key'].item())
        n=len(ids)
        if (stored!=key or masks.shape!=(n,*shape) or boxes.shape!=(n,4) or vectors.ndim!=2 or vectors.shape[0]!=n or
            scores.shape!=(n,) or clipped.shape!=(n,) or not np.isfinite(vectors).all() or not np.isfinite(scores).all()):return None
        items=[]
        for i in range(n):
            mask=masks[i].astype(np.uint8);box=[int(x) for x in boxes[i]]
            if not mask.any() or not (0<=box[0]<box[2]<=shape[1] and 0<=box[1]<box[3]<=shape[0]):return None
            items.append({'id':str(ids[i]),'mask':mask,'box':box,'center':((box[0]+box[2])/2,(box[1]+box[3])/2),
                          'score':float(scores[i]),'vector':vectors[i],'clipped':bool(clipped[i])})
        return items
    except (OSError,ValueError,KeyError,EOFError):return None


def save(key,items):
    if not items:return
    CACHE_ROOT.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=key+'.',suffix='.npz',dir=CACHE_ROOT)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez_compressed(f,key=np.asarray(key),masks=np.stack([x['mask'] for x in items]),
                boxes=np.asarray([x['box'] for x in items],dtype=np.int32),
                vectors=np.stack([x['vector'] for x in items]).astype(np.float32),
                scores=np.asarray([x.get('score',0) for x in items],np.float32),ids=np.asarray([x['id'] for x in items]),
                clipped=np.asarray([x.get('clipped',False) for x in items],np.uint8))
        os.replace(name,CACHE_ROOT/(key+'.npz'))
    finally:
        if os.path.exists(name):os.unlink(name)
