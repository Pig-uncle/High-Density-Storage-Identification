"""Registration + local-model acceptance on the previously recorded camera pairs."""
import html
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

APP=Path(__file__).resolve().parents[1];ROOT=APP.parents[1]
sys.path[:0]=[str(APP),str(APP.parent/'inventory_count_app')]
import photo_change as p
import web_app

OLD=ROOT/'outputs/real_photo_acceptance_20261110'
OUT=ROOT/'outputs/registration_acceptance_20261111'
PARAMS={'min_ecc':.79,'pixel_threshold':35,'min_change_fraction':.0015,'similarity':.8,'movement':.04}


def write_summary(rows,controls,negatives):
    target=[r for r in rows if r['previous_status']=='unreliable']
    regression=[r for r in rows if r['previous_status']=='changes']
    summary={'target_count':len(target),'newly_registered':sum(r['registration']=='pass' for r in target),
             'target_unreliable':sum(r['registration']!='pass' for r in target),
             'previous_pass_count':len(regression),'previous_still_pass':sum(r['registration']=='pass' for r in regression),
             'model_runs':sum('model' in r for r in target),'model_statuses':dict(Counter(r['model']['status'] for r in target if 'model'in r)),
             'negative_pairs':len(negatives),'negative_rejected':sum(r['registration']=='reject' for r in negatives),
             'controls':controls,'params':PARAMS,'sam_long_side':768,'ground_truth':'真实照片无人工逐件真值；结果待人工核验'}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>相机照片配准优化验收</title>',
      '<style>body{font:16px system-ui;margin:2rem}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}tr:nth-child(even){background:#f6f7f8}</style>',
      '<h1>相机照片配准优化验收</h1><p>真实照片未获得逐件人工真值，疑似变化不是确认变化；既不能计算真实误报率，也不能把无法比较视为无变化。参数依据本批照片探索，非独立数据集评测。</p>',
      '<p>保留 ECC ≥ 0.79、旋转 ≤ 5°、横纵平移各 ≤ 8%；新增特征定位与核验。若缩放使位移随位置变化，特征配准以图像中心位移计算，原 ECC 路径沿用原来的平移定义。</p>',
      '<table><tr><th>库位</th><th>原结果</th><th>本次配准</th><th>说明</th><th>对照</th><th>真实模型结果</th></tr>']
    for r in rows:
        prior='拒绝' if r['previous_status']=='unreliable' else '通过'
        loc=html.escape(r['location']);reg='通过' if r['registration']=='pass' else '无法可靠比较'
        note=html.escape(r.get('message',''))
        pair=f'<a href="../real_photo_acceptance_20261110/previews/{loc}.jpg">原始照片对照</a>'
        if r.get('aligned_preview'): pair+=f' · <a href="{html.escape(r["aligned_preview"])}">配准预览</a>'
        model='未运行（配准拒绝或回归样本）'
        if 'model' in r:
            m=r['model'];count=Counter(c['kind'] for c in m.get('changes',[]))
            model=html.escape(m['message'])+'；'+html.escape('、'.join(f'{k} {v}' for k,v in count.items()))
            if 'annotation' in m.get('files',{}):model+=f' · <a href="model_runs/{m["id"]}/annotation.png">模型标注</a>'
        lines.append(f'<tr><td>{loc}</td><td>{prior}</td><td>{reg}</td><td>{note}</td><td>{pair}</td><td>{model}</td></tr>')
    lines.append('</table><h2>已知无变化对照</h2><ul>')
    for c in controls:
        lines.append('<li>'+html.escape(c['name']+'：'+c['status']+'，'+c['message']+f'，提示 {c["alert_count"]} 条')+'</li>')
    lines.append('</ul><p>上述对照是同一照片及其人为变换，不等价于真实未变化的不同时间采集照片。</p></html>')
    (OUT/'index.html').write_text('\n'.join(lines),encoding='utf-8')
    print('SUMMARY',json.dumps(summary,ensure_ascii=False),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    old=json.loads((OLD/'results.json').read_text(encoding='utf-8'))
    selected=[r for r in old if r.get('reference') and r['location'].split('.')[1]=='2']
    rows=[];negatives=[];controls=[]
    for rec in selected:
        loc=rec['location'];a,_=p.reference_bytes(loc);b=(ROOT/rec['new_image']).read_bytes()
        before=p.read_image_bytes(a);after=p.read_image_bytes(b);details={}
        row={'location':loc,'previous_status':rec['status'],'registration':'reject'}
        try:
            aligned,warp,ecc=p.align(before,after,p.presets()[loc]['roi'],PARAMS['min_ecc'],details=details)
            row.update(registration='pass',ecc=round(ecc,4),alignment=details,message=f"{details['method']}；ECC={ecc:.3f}")
            small=lambda x:cv2.resize(x,(800,round(x.shape[0]*800/x.shape[1])),interpolation=cv2.INTER_AREA)
            a1=small(before);a2=small(aligned)
            x1,y1,x2,y2=p.roi_pixels(p.presets()[loc]['roi'],a1.shape)
            for img in (a1,a2):cv2.rectangle(img,(x1,y1),(x2,y2),(0,0,255),2)
            file=OUT/'aligned'/f'{loc}.png';file.parent.mkdir(exist_ok=True)
            p.save_image(file,np.hstack((a1,a2)));row['aligned_preview']=file.relative_to(OUT).as_posix()
        except p.Unreliable as exc: row['message']=str(exc)
        rows.append(row)
        print('REG',loc,row['registration'],row['message'],flush=True)
        (OUT/'rows.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    for one,two in [('2.1.1','2.1.2'),('2.2.1','2.2.2'),('3.2.2','3.2.3'),('7.2.2','7.2.3'),('4.2.1','4.2.2')]:
        a,_=p.reference_bytes(one);b,_=p.reference_bytes(two)
        entry={'pair':one+' -> '+two,'registration':'pass'}
        try:
            p.align(p.read_image_bytes(a),p.read_image_bytes(b),p.presets()[one]['roi'])
        except p.Unreliable as exc:entry.update(registration='reject',message=str(exc))
        negatives.append(entry);print('NEG',entry,flush=True)
    # Only newly accepted target pairs run models; prior successful pairs are regression-checked above.
    model_args=web_app.args_from_config({'sam3_long_side':768},OUT); model_args.log_callback=print
    p.RECORDS=OUT/'model_runs'
    for row in rows:
        if row['previous_status']!='unreliable' or row['registration']!='pass':continue
        rec=next(r for r in selected if r['location']==row['location'])
        a,_=p.reference_bytes(row['location']);b=(ROOT/rec['new_image']).read_bytes()
        result=p.run(row['location'],a,b,PARAMS,model_args,print)
        row['model']=result
        print('MODEL',row['location'],result['status'],'alerts',len(result['changes']),flush=True)
        (OUT/'rows.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    a,_=p.reference_bytes('2.2.3');image=p.read_image_bytes(a)
    transform=np.float32([[1,0,4],[0,1,3]])
    shifted=cv2.warpAffine(image,transform,(image.shape[1],image.shape[0]),borderMode=cv2.BORDER_REFLECT)
    shifted=cv2.convertScaleAbs(shifted,alpha=1,beta=4)
    ok,encoded=cv2.imencode('.png',shifted)
    if not ok:raise RuntimeError('failed to encode synthetic control')
    for name,b in [('相同图片',a),('同图轻微平移与亮度扰动',encoded.tobytes())]:
        result=p.run('2.2.3',a,b,PARAMS,model_args,print)
        controls.append({'name':name,'status':result['status'],'message':result['message'],
                         'alert_count':len(result['changes']),'record':result['id']})
        print('CONTROL',controls[-1],flush=True)
    (OUT/'rows.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'negative_pairs.json').write_text(json.dumps(negatives,ensure_ascii=False,indent=2),encoding='utf-8')
    write_summary(rows,controls,negatives)

if __name__=='__main__':main()
