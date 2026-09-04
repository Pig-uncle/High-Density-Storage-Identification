"""Reproducible local acceptance, phase separation keeps labels independent."""
import sys
import json
import time
from pathlib import Path
from dataclasses import asdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image, ImageDraw
import web_app as web
from run_text_prompt_count import (collect_sam3_candidates, write_candidate_assets,
    white_background_crop, read_image, crop_image, build_text_catalog, QwenTextClassifier, clear_cuda)
from mobileclip_classifier import MobileCLIPClassifier

ROOT = web.REPO_ROOT
OUT = ROOT / "outputs/mobileclip_acceptance"
OUT.mkdir(parents=True, exist_ok=True)
config = web.load_config()
web.SESSION.config = config
args = web.args_from_config(config, OUT)
args.log_callback = print
catalog = build_text_catalog(Path(config["catalog_xlsx"]), config["sheet_name"])

def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def sam():
    # Exact white preservation, edge clipping, thin object and invalid masks.
    image = np.arange(30*40*3, dtype=np.uint8).reshape(30,40,3)
    mask = np.zeros((30,40), np.uint8); mask[:25,1:3] = 1
    white, raw = white_background_crop(image, mask, (0,0,5,25))
    local = crop_image(mask,(0,0,5,25)) > 0
    assert np.all(white[~local] == 255) and np.array_equal(white[local],raw[local])
    for bad in [np.zeros_like(mask), np.zeros((1,1), np.uint8)]:
        try: white_background_crop(image, bad, (0,0,5,25))
        except ValueError: pass
        else: raise AssertionError("invalid mask accepted")
    paths = [ROOT / f"test/{i}.jpeg" for i in range(1,7)]
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    candidates, stats = collect_sam3_candidates(args, paths)
    write_candidate_assets(candidates, OUT)
    rows=[]
    for i,c in enumerate(candidates):
        if c.crop_path:
            a=read_image(c.crop_path); b=read_image(c.raw_crop_path)
            local=crop_image(c.mask,c.bbox)>0
            assert np.all(a[~local]==255) and np.array_equal(a[local],b[local])
        rows.append({"index":i,"image":str(c.image_path),"bbox":c.bbox,"crop":str(c.crop_path or ''),"raw":str(c.raw_crop_path or ''),"mask":str(c.mask_path or ''),"asset_error":c.asset_error})
    save("candidates.json", rows)
    save("sam_metrics.json", {**stats,"seconds":time.perf_counter()-start,"peak_allocated_mb":torch.cuda.max_memory_allocated()/2**20,"mask_tests":"passed"})
    for page in range(0,len(rows),24):
        sheet=Image.new('RGB',(1200, 6*170),'white'); draw=ImageDraw.Draw(sheet)
        for n,r in enumerate(rows[page:page+24]):
            if not r['crop']: continue
            im=Image.open(r['crop']); im.thumbnail((290,140))
            x=(n%4)*300; y=(n//4)*170
            sheet.paste(im,(x,y+25)); draw.text((x+3,y+2),f"#{r['index']} source {Path(r['image']).stem}",fill='black')
        sheet.save(OUT/f"contact_{page//24}.jpg")
    print('SAM_COMPLETE',len(rows),flush=True)

def evaluate():
    rows=json.loads((OUT/'candidates.json').read_text(encoding='utf-8'))
    labels=json.loads((OUT/'labels.json').read_text(encoding='utf-8'))
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter(); e=MobileCLIPClassifier(args.mobileclip_model_dir)
    load_s=time.perf_counter()-start
    start=time.perf_counter(); audit=e.prepare(catalog,args.mobileclip_cache_dir); cold=time.perf_counter()-start
    start=time.perf_counter(); hit=e.prepare(catalog,args.mobileclip_cache_dir); warm=time.perf_counter()-start
    assert hit['cache_hit']
    results=[]
    for r in rows:
        if not r['crop']: continue
        start=time.perf_counter()
        predictions={k:e.rank(r[k],.5) for k in ['raw','crop']}
        results.append({**r,'predictions':predictions,'seconds':time.perf_counter()-start})
        print('CLASSIFIED',r['index'],flush=True)
    metrics={"load_seconds":load_s,"prototype_seconds":cold,"warm_cache_seconds":warm,"peak_allocated_mb":torch.cuda.max_memory_allocated()/2**20,"audit":audit,"alpha":.5}
    for view in ['raw','crop']:
        for mode in ['image','text','fusion']:
            evaluable=[r for r in results if str(r['index']) in labels and labels[str(r['index'])]]
            n=len(evaluable)
            metrics[f'{view}_{mode}']={'n':n,'top1':sum(r['predictions'][view][mode][0]['name'] in labels[str(r['index'])] for r in evaluable)/n if n else None,'top5':sum(any(p['name'] in labels[str(r['index'])] for p in r['predictions'][view][mode]) for r in evaluable)/n if n else None}
    save('predictions.json',results); save('metrics.json',metrics)
    del e; clear_cuda()
    q=QwenTextClassifier(args.qwen_model_dir,args.device,args.qwen_name_max_new_tokens,args.qwen_spec_max_new_tokens,'transformers',print,False)
    qresults=[]
    for source in range(1,7):
        r=next((r for r in rows if Path(r['image']).stem==str(source) and r['crop']),None)
        if r:
            qresults.append({'index':r['index'],'result':q.classify(Path(r['crop']),catalog,args)})
            save('qwen_regression.json',qresults)
    del q; clear_cuda()

if __name__=='__main__':
    {'sam':sam,'evaluate':evaluate}[sys.argv[1]]()
