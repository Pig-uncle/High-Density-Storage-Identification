"""Non-destructively mirror workbook and captured photos into test/ by location.

Copies are byte-identical; all existing paths are left untouched. The workbook's
in-cell image relationship is the source of truth, including rows without items.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/inventory_reasoning_app'))
from catalog_photos import embedded_cell_images

WORKBOOK=ROOT/'data/密集库1-8库.xlsx'
SOURCE=ROOT/'data/2026-11-10'
DEST=ROOT/'test'
EXCEL=DEST/'Excel_参考图'
CAMERA=DEST/'2026-11-10_相机'
INDEX=DEST/'图片索引.json'


def digest(data): return hashlib.sha256(data).hexdigest()


def image_format(data):
    with Image.open(io.BytesIO(data)) as img:
        fmt=img.format
        img.verify()
    if fmt not in ('PNG','JPEG'): raise ValueError(f'不支持的图片格式：{fmt}')
    return '.png' if fmt=='PNG' else '.jpeg'


def workbook_plan():
    wb=load_workbook(WORKBOOK,read_only=True,data_only=True)
    try: rows=list(wb['Sheet2'].iter_rows(values_only=True))
    finally: wb.close()
    headers=[str(v or '').strip() for v in rows[0]]
    col=headers.index('库位')
    image_map=embedded_cell_images(WORKBOOK,'Sheet2')
    entries=[]; seen=set()
    with ZipFile(WORKBOOK) as z:
        for cell,member in sorted(image_map.items(),key=lambda x:int(x[0][1:])):
            if not re.fullmatch(r'E[1-9][0-9]*',cell): raise ValueError(f'非照片列图片：{cell}')
            row=int(cell[1:]); location=str(rows[row-1][col] or '').strip()
            if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+',location) or location in seen:
                raise ValueError(f'Excel 图片没有唯一的库位：{cell} -> {location!r}')
            seen.add(location)
            data=z.read(member); suffix=image_format(data)
            entries.append({'location':location,'cell':cell,'member':member,'sha256':digest(data),
                            'filename':location+suffix,'size':len(data)})
    return entries


def camera_plan():
    entries=[];seen=set()
    for metadata in sorted(SOURCE.rglob('record.json')):
        raw=metadata.read_bytes(); record=json.loads(raw.decode('utf-8-sig'))
        cabinet,layer,grid=(record.get(k) for k in ('cabinet','layer','grid'))
        if not all(isinstance(x,int) and not isinstance(x,bool) and x>0 for x in (cabinet,layer,grid)):
            raise ValueError(f'采集记录的库位编号无效：{metadata}')
        loc=f'{cabinet}.{layer}.{grid}'
        if loc in seen: raise ValueError(f'采集库位重复：{loc}')
        seen.add(loc)
        expected=(f'{cabinet}号柜',f'{layer}层',f'{grid}格','record.json')
        if metadata.relative_to(SOURCE).parts != expected or record.get('locationRfid')!=f'shelf_{cabinet}_{layer}_{grid}':
            raise ValueError(f'目录与采集记录库位不一致：{metadata}')
        if record.get('image_file')!='image.png': raise ValueError(f'图片文件名异常：{metadata}')
        image=metadata.parent/'image.png'; data=image.read_bytes()
        if digest(data)!=str(record.get('image_sha256','')).lower(): raise ValueError(f'图片哈希不匹配：{image}')
        if image_format(data)!='.png': raise ValueError(f'采集图片格式不是 PNG：{image}')
        entries.append({'location':loc,'source_image':image.relative_to(ROOT).as_posix(),
                        'source_record':metadata.relative_to(ROOT).as_posix(),
                        'sha256':digest(data),'record_sha256':digest(raw),'size':len(data),
                        'filename':loc+'.png','record_filename':loc+'.record.json'})
    return entries


def execute(excel,camera):
    # Fail before creating or overwriting anything if any destination exists.
    if EXCEL.exists() or CAMERA.exists() or INDEX.exists():
        raise FileExistsError('目标目录或索引已存在；为保护现有文件，未覆盖任何内容')
    EXCEL.mkdir(); CAMERA.mkdir()
    with ZipFile(WORKBOOK) as z:
        for e in excel:
            data=z.read(e['member'])
            if digest(data)!=e['sha256']: raise IOError(f"工作簿图片在执行期间变化：{e['cell']}")
            with (EXCEL/e['filename']).open('xb') as f:f.write(data)
    for e in camera:
        for source,target,expected in [(ROOT/e['source_image'],CAMERA/e['filename'],e['sha256']),
                                       (ROOT/e['source_record'],CAMERA/e['record_filename'],e['record_sha256'])]:
            data=source.read_bytes()
            if digest(data)!=expected:raise IOError(f'源文件在执行期间变化：{source}')
            with target.open('xb') as f:f.write(data)
    for e in excel:
        if digest((EXCEL/e['filename']).read_bytes())!=e['sha256']:raise IOError(f"复制校验失败：{e['filename']}")
    for e in camera:
        if digest((CAMERA/e['filename']).read_bytes())!=e['sha256'] or digest((CAMERA/e['record_filename']).read_bytes())!=e['record_sha256']:
            raise IOError(f"复制校验失败：{e['filename']}")
    index={'workbook':'data/密集库1-8库.xlsx','sheet':'Sheet2','camera_directory':'data/2026-11-10',
           'excel_directory':'test/Excel_参考图','camera_copy_directory':'test/2026-11-10_相机',
           'excel':excel,'camera':camera}
    with INDEX.open('x',encoding='utf-8') as f:json.dump(index,f,ensure_ascii=False,indent=2)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    excel=workbook_plan(); camera=camera_plan()
    if len(excel)!=56 or len(camera)!=64: raise ValueError(f'照片数量不符合本次来源检查：Excel={len(excel)}，相机={len(camera)}')
    excel_locs={e['location'] for e in excel};camera_locs={e['location'] for e in camera}
    root_matches=[];root_conflicts=[]
    for e in excel:
        candidate=DEST/e['filename']
        if candidate.exists():
            (root_matches if digest(candidate.read_bytes())==e['sha256'] else root_conflicts).append(e['location'])
    summary={'execute':args.execute,'excel_photos':len(excel),'camera_photos':len(camera),
             'camera_metadata':len(camera),'both_sources':len(excel_locs&camera_locs),
             'camera_only':sorted(camera_locs-excel_locs),'excel_only':sorted(excel_locs-camera_locs),
             'existing_matching_root_photos':len(root_matches),'existing_different_root_photos':root_conflicts,
             'added_mib':round((sum(e['size'] for e in excel)+sum(e['size'] for e in camera))/1024/1024,1)}
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if args.execute:execute(excel,camera)


if __name__=='__main__':main()
