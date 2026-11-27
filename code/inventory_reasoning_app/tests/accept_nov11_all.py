"""Serial end-to-end test through the user's WebUI GPU lock for November camera pairs.

The already-tested 6.2.3 result is reused. Results and source photos are kept;
eight locations have no approved preset and are explicitly listed as untested.
"""
import html
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'outputs/nov11_all_photo_acceptance'
BASE = 'http://127.0.0.1:7860'
PARAMS = {'min_ecc': .79, 'pixel_threshold': 35, 'min_change_fraction': .0015,
          'similarity': .8, 'movement': .04, 'clip_batch_size': 4,
          'continue_on_unreliable': True}
CONFIG = {'sam3_model_dir':'models/sam3/facebook_sam3','mobileclip_model_dir':'models/mobileclip2/MobileCLIP2-S4',
          'sam3_prompts':'equipment,package','sam3_threshold':.15,'sam3_mask_threshold':.5,
          'sam3_long_side':1600,'min_area_ratio':.002,'max_area_ratio':.85,
          'dedupe_iou':.8,'dedupe_containment':.98,'max_candidates':0,'device':'cuda'}
PREVIOUS = ROOT/'outputs/nov11_photo_relaxed_acceptance/runs/20261111_195919_d5bbb4eb4be9/result.json'


def short(result, folder):
    candidates=result.get('candidate_counts') or {}
    timings=result.get('timings') or {}
    return {'location':result['location'], 'id':result['id'], 'record_folder':folder,
        'status':result['status'], 'message':result['message'],
        'reliable':result.get('comparison_reliable'), 'alignment':(result.get('alignment') or {}).get('method'),
        'sam_ran':'sam_and_mask_filter' in timings, 'mobileclip_ran':'mobileclip' in timings,
        'before_candidates':candidates.get('before'), 'after_candidates':candidates.get('after'),
        'changes':len(result.get('changes') or []), 'uncertainties':len(result.get('uncertainties') or []),
        'seconds':result.get('seconds'), 'peak_mib':result.get('peak_torch_cuda_allocated_mib'),
        'quality_warnings':result.get('quality_warnings') or []}


def write_report(rows, skipped):
    rows.sort(key=lambda x: tuple(map(int, x['location'].split('.'))))
    camera=json.loads((ROOT/'test/2026-11-11_相机/图片索引.json').read_text(encoding='utf-8'))
    done={x['location'] for x in rows}; blocked={x['location'] for x in skipped}
    pending=sorted((x['location'] for x in camera['images'] if x['location'] not in done and x['location'] not in blocked),
                   key=lambda s:tuple(map(int,s.split('.'))))
    (OUT/'results.json').write_text(json.dumps({'results':rows,'not_run':skipped,'pending':pending},ensure_ascii=False,indent=2),encoding='utf-8')
    table=[]
    for row in rows:
        cells=(row['location'],row['status'],'是' if row['sam_ran'] else '否',
               '是' if row['mobileclip_ran'] else '否',f"{row['before_candidates']} / {row['after_candidates']}",
               row['changes'],row['uncertainties'],row['alignment'] or '—',row['seconds'],row['message'])
        table.append('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in cells)+
            '<td><a href="../../'+html.escape(row['record_folder'],quote=True)+'/result.json">详细记录</a> · '
            '<a href="../../test/2026-11-10_相机/'+row['location']+'.png">11月10日</a> · '
            '<a href="../../test/2026-11-11_相机/'+row['location']+'.png">11月11日</a></td></tr>')
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>11月11日照片批量测试</title>
<style>body{font:15px system-ui;margin:2rem}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:6px;text-align:left}tr:nth-child(even){background:#f6f7f8}</style>
<h1>11月10日与11日照片逐库位测试</h1><p>模型结果为未校准的人工复核线索。配准未核验时即使完成 SAM / MobileCLIP，也不能据此判断物品增减或无变化；没有逐件人工真值，不能计算准确率、误报率或漏报率。</p>
<p>使用默认长边 1600、批大小 4、配准失败继续处理。新照片存在明显低照度；两张图片必须来自同库位。下面为逐组实际执行结果，1号柜没有核定的固定框，未运行。</p>
<p>已记录 '''+str(len(rows))+''' 组；有参考框但尚未测试 '''+str(len(pending))+''' 组；没有已核定参考框 '''+str(len(skipped))+''' 组。</p>
<table><tr><th>库位</th><th>状态</th><th>SAM</th><th>MobileCLIP</th><th>候选旧/新</th><th>疑似变化</th><th>不确定</th><th>对齐方式</th><th>秒</th><th>说明</th><th>证据</th></tr>'''+''.join(table)+'</table><p>未运行：'+html.escape('、'.join(x['location'] for x in skipped))+'（无已核定参考框）。</p></html>'
    doc=doc.replace('</html>','<p>有参考框但尚未测试：'+html.escape('、'.join(pending) or '无')+'。</p></html>')
    (OUT/'index.html').write_text(doc,encoding='utf-8')


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    camera=json.loads((ROOT/'test/2026-11-11_相机/图片索引.json').read_text(encoding='utf-8'))
    locations=sorted((x['location'] for x in camera['images']),key=lambda s:tuple(map(int,s.split('.'))))
    preset_response=requests.get(BASE+'/api/photo-change/presets',timeout=15)
    preset_response.raise_for_status()
    presets=preset_response.json()['locations']
    eligible=[loc for loc in locations if loc in presets and not presets[loc].get('unavailable_reason')]
    skipped=[{'location':loc,'reason':'没有已核定的库位照片及固定框'} for loc in locations if loc not in eligible]
    assert len(eligible)==56 and len(skipped)==8 and '6.2.3' in eligible
    previous=json.loads(PREVIOUS.read_text(encoding='utf-8'))
    assert previous['location']=='6.2.3' and previous.get('params',{}).get('continue_on_unreliable') is True
    rows=[short(previous,PREVIOUS.parent.relative_to(ROOT).as_posix())]
    write_report(rows,skipped)
    for loc in eligible:
        if loc=='6.2.3':continue
        old=ROOT/'test/2026-11-10_相机'/f'{loc}.png'
        new=ROOT/'test/2026-11-11_相机'/f'{loc}.png'
        if not old.is_file() or not new.is_file():
            rows.append({'location':loc,'id':'','record_folder':'','status':'not_run','message':'缺少照片',
                'reliable':False,'alignment':None,'sam_ran':False,'mobileclip_ran':False,
                'before_candidates':None,'after_candidates':None,'changes':0,'uncertainties':0,
                'seconds':None,'peak_mib':None,'quality_warnings':[]})
            write_report(rows,skipped);continue
        print('START',loc,flush=True)
        while True:
            try:
                with old.open('rb') as a, new.open('rb') as b:
                    response=requests.post(BASE+'/api/photo-change/compare',
                        data={'location':loc,'confirmed':'true','parameters':json.dumps(PARAMS),'config':json.dumps(CONFIG)},
                        files={'before_file':('before.png',a,'image/png'),'after_file':('after.png',b,'image/png')},
                        timeout=(10,600))
                if response.status_code==409:
                    print('WAIT',loc,'WebUI 正在执行其他任务，等待释放',flush=True);time.sleep(10);continue
                response.raise_for_status()
                result=response.json()
                if result.get('location')!=loc or result.get('pipeline_version')!='sam_entity_batch_v1':
                    raise ValueError('服务返回了错误库位或非预期版本')
                rows.append(short(result,f"outputs/photo_change_runs/{result['id']}"))
                break
            except (requests.RequestException,ValueError) as exc:
                rows.append({'location':loc,'id':'','record_folder':'','status':'request_error',
                    'message':str(exc),'reliable':False,'alignment':None,'sam_ran':False,'mobileclip_ran':False,
                    'before_candidates':None,'after_candidates':None,'changes':0,'uncertainties':0,
                    'seconds':None,'peak_mib':None,'quality_warnings':[]})
                break
        write_report(rows,skipped)
        print('RESULT',json.dumps(rows[-1] if rows[-1]['location']==loc else next(r for r in rows if r['location']==loc),ensure_ascii=False),flush=True)
    print('COMPLETE',len(rows),'skipped',len(skipped),flush=True)


if __name__=='__main__':main()
