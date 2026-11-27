"""Real-model acceptance for SAM-entity photo comparison, offline only."""
import html
import json
import sys
from pathlib import Path

import cv2
import numpy as np
APP=Path(__file__).resolve().parents[1];ROOT=APP.parents[1]
sys.path[:0]=[str(APP),str(APP.parent/'inventory_count_app')]
import photo_change as p
import photo_change_cache as cache
import web_app

OUT=ROOT/'outputs/entity_compare_acceptance_final_20261111'
OLD=ROOT/'outputs/photo_change_runs/20261111_163232_a8caab00c5d5'
PARAMS={'min_ecc':.79,'pixel_threshold':35,'min_change_fraction':.0015,'similarity':.8,'movement':.04,'clip_batch_size':4}


def verify_record(r):
    folder=p.RECORDS/r['id']
    assert r['pipeline_version']=='sam_entity_batch_v1'
    assert all(c.get('source')=='sam_instance' for c in r.get('changes',[]))
    if r.get('candidates'):
        ids={c['id']:c for side in r['candidates'].values() for c in side}
        for change in r['changes']:
            for field in ('before_id','after_id'):
                if field in change:assert change[field] in ids
        for c in ids.values():
            crop=p.read_image_bytes((folder/c['crop']).read_bytes())
            mask=cv2.imdecode(np.frombuffer((folder/c['mask']).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
            assert mask is not None and mask.any() and mask.shape==crop.shape[:2]
            assert np.all(crop[mask==0]==255)


def short(name,r,expected):
    return {'name':name,'expected':expected,'id':r['id'],'status':r['status'],'message':r['message'],
            'changes':len(r.get('changes',[])),'kinds':[x['kind'] for x in r.get('changes',[])],
            'uncertainties':len(r.get('uncertainties',[])),'unsegmented':r.get('unsegmented_difference'),
            'candidate_counts':r.get('candidate_counts'),'deduplicated':{k:len(v) for k,v in r.get('deduplicated',{}).items()},
            'cache':r.get('reference_cache'),'timings':r.get('timings'),'seconds':r['seconds'],
            'batch_sizes':r.get('clip_batch_sizes'),'peak_mib':r.get('peak_torch_cuda_allocated_mib')}


def write_report(results):
    (OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=[]
    for r in results:
        rid=html.escape(r['id']);name=html.escape(r['name']);status=html.escape(r['message'])
        ann=OUT/'runs'/r['id']/'annotation.png'
        link=f'<a href="runs/{rid}/annotation.png">SAM 轮廓标注</a>' if ann.is_file() else '无标注'
        rows.append(f'<tr><td>{name}</td><td>{status}</td><td>{r["changes"]}</td><td>{r["uncertainties"]}</td><td>{r["seconds"]}</td><td>{link} · <a href="runs/{rid}/result.json">详细记录</a></td></tr>')
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>实体对比验收</title>
<style>body{font:16px system-ui;margin:2rem}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}</style>
<h1>分割实体批量对比验收</h1><p>真实照片没有逐项人工真值，提示不代表确认变化。合成样本用于流程测试，不代表真实场景准确率；分割遗漏或拆分会单独标记待复核。</p>
<table><tr><th>样本</th><th>结果</th><th>SAM 候选变化提示</th><th>待复核关系</th><th>耗时/秒</th><th>证据</th></tr>'''+''.join(rows)+'</table></html>'
    (OUT/'index.html').write_text(doc,encoding='utf-8')


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    p.RECORDS=OUT/'runs';cache.CACHE_ROOT=OUT/'reference_cache'
    old_result=json.loads((OLD/'result.json').read_text(encoding='utf-8'))
    assert old_result['location']=='2.2.1'
    before=(OLD/'before.original').read_bytes();after=(OLD/'after.original').read_bytes()
    results=[]
    for name in ('2.2.1 冷启动','2.2.1 参考缓存命中'):
        args=web_app.args_from_config({'sam3_long_side':1600},OUT);args.log_callback=lambda x:print(x,flush=True)
        r=p.run('2.2.1',before,after,PARAMS,args,lambda x:print(x,flush=True));verify_record(r)
        results.append(short(name,r,'用户观察大体未变，未逐件标注'))
        print('CASE',json.dumps(results[-1],ensure_ascii=False),flush=True);write_report(results)
    source,_=p.reference_bytes('2.1.1')
    for kind in ('added','removed','moved'):
        path=ROOT/f'outputs/photo_change_acceptance/synthetic_{kind}.png'
        args=web_app.args_from_config({'sam3_long_side':768},OUT);args.log_callback=lambda x:print(x,flush=True)
        r=p.run('2.1.1',source,path.read_bytes(),PARAMS,args,lambda x:print(x,flush=True));verify_record(r)
        results.append(short('合成 '+kind,r,'人为裁贴或修补，不是自然拍摄'))
        print('CASE',json.dumps(results[-1],ensure_ascii=False),flush=True);write_report(results)
    args=web_app.args_from_config({'sam3_long_side':768},OUT);args.log_callback=lambda x:print(x,flush=True)
    r=p.run('2.1.1',source,source,PARAMS,args,lambda x:print(x,flush=True));verify_record(r)
    results.append(short('同图无变化对照',r,'已知同一张图'))
    print('CASE',json.dumps(results[-1],ensure_ascii=False),flush=True);write_report(results)

if __name__=='__main__':main()
