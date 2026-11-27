"""Reproducible local preflight and optional real-model tests for the 2026-11-10 capture.

Inputs are immutable. A preflight pass is not a visual ground-truth label.
"""
import argparse
import hashlib
import html
import io
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

APP=Path(__file__).resolve().parents[1]
ROOT=APP.parents[1]
sys.path[:0]=[str(APP),str(APP.parent/'inventory_count_app')]
import photo_change as p

INPUT=ROOT/'data/2026-11-10'
OUT=ROOT/'outputs/real_photo_acceptance_20261110'
PARAMS={'min_ecc':.79,'pixel_threshold':35,'min_change_fraction':.0015,'similarity':.8,'movement':.04}


def thumb(data, roi):
    with Image.open(io.BytesIO(data)) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((580,430))
    draw=ImageDraw.Draw(im)
    x1,y1,x2,y2=roi
    draw.rectangle((x1*im.width,y1*im.height,x2*im.width,y2*im.height),outline='red',width=3)
    return im


def render_pair(location,before,after,roi):
    a,b=thumb(before,roi),thumb(after,roi)
    sheet=Image.new('RGB',(1180,480),'white')
    draw=ImageDraw.Draw(sheet)
    draw.text((12,8),f'{location}   workbook reference',fill='black')
    draw.text((602,8),f'{location}   {INPUT.name}',fill='black')
    sheet.paste(a,(10+(580-a.width)//2,30))
    sheet.paste(b,(600+(580-b.width)//2,30))
    file=OUT/'previews'/f'{location}.jpg'
    file.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(file,quality=84,optimize=True)
    return file.relative_to(OUT).as_posix()


def scan():
    presets=p.presets()
    records=[]
    for metadata in sorted(INPUT.rglob('record.json')):
        item=json.loads(metadata.read_text(encoding='utf-8-sig'))
        cabinet,layer,grid=(item.get(k) for k in ('cabinet','layer','grid'))
        location=f'{cabinet}.{layer}.{grid}'
        expected=(f'{cabinet}号柜',f'{layer}层',f'{grid}格')
        relative=metadata.relative_to(INPUT)
        image=metadata.parent/str(item.get('image_file',''))
        rec={'location':location,'record':metadata.relative_to(ROOT).as_posix(),
             'new_image':image.relative_to(ROOT).as_posix(),
             'rfid_reader_bypassed':'rfid_reader_bypassed' in item.get('rfid_detail',''),
             'rfid_count':len(item.get('rfids',[])),'status':'unreliable',
             'manual_truth':'未标注，需人工核验'}
        if tuple(relative.parts[:-1]) != expected or item.get('locationRfid') != f'shelf_{cabinet}_{layer}_{grid}':
            rec['message']='目录和元数据库位不一致'; records.append(rec); continue
        if not image.is_file() or image.name!='image.png':
            rec['message']='缺少预期图片'; records.append(rec); continue
        after_data=image.read_bytes()
        if hashlib.sha256(after_data).hexdigest()!=item.get('image_sha256'):
            rec['message']='图片哈希与采集记录不一致'; records.append(rec); continue
        rec['integrity']='通过'
        if location not in presets:
            rec['status']='no_reference'; rec['message']='旧表没有此库位的参考照片，不可比较'
            records.append(rec); print(location,rec['message'],flush=True); continue
        before_data,reference=p.reference_bytes(location)
        rec['reference']=reference
        before=p.read_image_bytes(before_data); after=p.read_image_bytes(after_data)
        rec['before_shape']=[before.shape[1],before.shape[0]]
        rec['after_shape']=[after.shape[1],after.shape[0]]
        rec['preview']=render_pair(location,before_data,after_data,presets[location]['roi'])
        try:
            aligned,warp,ecc=p.align(before,after,presets[location]['roi'],PARAMS['min_ecc'])
            mask,boxes,shift=p.pixel_changes(before,aligned,presets[location]['roi'],PARAMS['pixel_threshold'],PARAMS['min_change_fraction'])
            rec.update(status='preflight_pass',message='配准初检通过；变化仍需模型和人工核验',ecc=round(ecc,4),
                       pixel_regions=len(boxes), exposure_shift=round(shift,2))
        except p.Unreliable as exc:
            rec['message']=str(exc)
        records.append(rec)
        print(location,rec['status'],rec['message'],flush=True)
        (OUT/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    return records


def report(records):
    counts=Counter(r['status'] for r in records)
    rows=[]
    for r in records:
        loc=html.escape(r['location']); status=html.escape({'no_reference':'无旧参考图','unreliable':'无法可靠比较',
             'preflight_pass':'配准初检通过','changes':'疑似变化','no_observed_change':'可见区域未发现明显变化'}.get(r['status'],r['status']))
        message=html.escape(r['message'])
        new_file=quote(Path(os.path.relpath(ROOT/r['new_image'],OUT)).as_posix(),safe='/')
        preview=(f'<a href="{html.escape(r["preview"])}">打开照片对照及预设框</a> · ' if r.get('preview') else '无旧参考图 · ')
        preview+=f'<a href="{new_file}">本次原图</a>'
        model='未进行模型对比'
        if r.get('model_record'):
            folder=OUT/'model_runs'/r['model_record']
            details=json.loads((folder/'result.json').read_text(encoding='utf-8'))
            kinds=Counter(x.get('kind','疑似变化') for x in details.get('changes',[]))
            model=('无法可靠比较，未得出变化结论' if details['status']=='unreliable' else
                   (', '.join(f'{html.escape(k)} {v}' for k,v in kinds.items()) or '无明显变化提示，需复核'))
            if (folder/'annotation.png').exists(): model+=f' · <a href="model_runs/{html.escape(r["model_record"])}/annotation.png">打开模型标注</a>'
            model+=f' · <a href="model_runs/{html.escape(r["model_record"])}/result.json">查看记录</a>'
        rows.append(f'<tr><td>{loc}</td><td>{status}</td><td>{message}</td><td>{preview}</td><td>{model}</td><td>待人工标注</td></tr>')
    title=html.escape(INPUT.name)
    bypassed=sum(r['rfid_reader_bypassed'] for r in records)
    rfid_note=f'其中 {bypassed} 份采集记录显示 RFID 读取被绕过；空标签列表不代表库存为空。'
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>采集照片对比验收</title>
<style>body{font:16px system-ui;margin:2rem;max-width:1500px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}tr:nth-child(even){background:#f6f7f8}.warn{color:#9c3c00}</style>
<h1>'''+title+''' 采集照片验收</h1><p>红框是旧版预设按各图原比例直接绘制，仅供检查视野，不代表已对齐或区域准确。请结合原图核对。</p>
<p class="warn">未标注真实变化，不计算准确率。无法比较不等于没有变化。'''+rfid_note+'''</p>
<p>配准参数：ECC ≥ 0.79，旋转 ≤ 5°，横、纵平移各 ≤ 8%；模型测试 SAM 长边 768，同库位和红框必须人工确认。</p>
<table><thead><tr><th>库位</th><th>状态</th><th>结果</th><th>照片</th><th>模型结果</th><th>人工真值</th></tr></thead><tbody>'''+''.join(rows)+'</tbody></table></html>'
    (OUT/'index.html').write_text(doc,encoding='utf-8')
    manual=OUT/'人工验收表.md'
    if not manual.exists():
        lines=[f'# {INPUT.name} 照片对比人工验收','',
               '请逐组查看原图和模型标注，再填写人工结论。未检查的项目保留“待核验”；不确定、被遮挡或无参考图时不要填写“无变化”。',
               '', '| 库位 | 照片与标注 | 人工结论 | 备注 |', '|---|---|---|---|']
        for r in records:
            links=[]
            if r.get('preview'): links.append(f'[照片对照]({r["preview"]})')
            else:
                source=quote(Path(os.path.relpath(ROOT/r['new_image'],OUT)).as_posix(),safe='/')
                links.append(f'[本次原图]({source})（无旧参考图）')
            if r.get('model_record') and (OUT/'model_runs'/r['model_record']/'annotation.png').exists():
                links.append(f'[模型标注](model_runs/{r["model_record"]}/annotation.png)')
            lines.append(f'| {r["location"]} | {" / ".join(links) if links else "无旧参考图"} | 待核验 |  |')
        manual.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    summary={'count':len(records),'statuses':dict(counts),'integrity_pass':sum(r.get('integrity')=='通过' for r in records),
             'rfid_bypassed':sum(r['rfid_reader_bypassed'] for r in records),
             'rfid_nonempty':sum(r['rfid_count']>0 for r in records),
             'params':PARAMS,'manual_truth':'未标注，不计算准确率'}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('SUMMARY',json.dumps(summary,ensure_ascii=False),flush=True)


def main():
    global INPUT, OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=INPUT,help='采集日期目录，须位于工程目录内')
    parser.add_argument('--output',type=Path,help='新建的验收目录，须位于工程目录内；默认自动生成')
    parser.add_argument('--run-models',action='store_true')
    args=parser.parse_args()
    INPUT=args.input.resolve()
    if ROOT.resolve() not in INPUT.parents or not INPUT.is_dir(): parser.error('输入须为工程目录内已存在的采集目录')
    OUT=(args.output or ROOT/'outputs'/f'real_photo_acceptance_{INPUT.name}_{time.strftime("%Y%m%d_%H%M%S")}').resolve()
    if ROOT.resolve() not in OUT.parents: parser.error('输出须在工程目录内')
    OUT.mkdir(parents=True,exist_ok=False)
    records=scan()
    if not records:
        raise ValueError('采集目录中没有找到 record.json，不能输出空的验收结论')
    if args.run_models:
        import web_app
        model_args=web_app.args_from_config({'sam3_long_side':768},OUT)
        model_args.log_callback=print
        p.RECORDS=OUT/'model_runs'
        for rec in records:
            if rec['status']!='preflight_pass': continue
            before,_=p.reference_bytes(rec['location'])
            result=p.run(rec['location'],before,(ROOT/rec['new_image']).read_bytes(),PARAMS,model_args,print)
            rec['status']=result['status']; rec['message']=result['message']; rec['model_record']=result['id']
            print('MODEL',rec['location'],rec['status'],flush=True)
            (OUT/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    report(records)


if __name__=='__main__': main()
