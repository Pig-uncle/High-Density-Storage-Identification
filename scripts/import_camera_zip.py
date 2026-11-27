"""Import a dated camera ZIP into test/ after verifying every record, RGB image, and optional depth image.

Only explicitly validated ZIP members are copied; archive paths are never extracted.
Existing destination files are never overwritten. Run without --execute to audit.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def audit(archive, archive_tag):
    entries = []
    base_date = archive_tag[:10]
    root = base_date + '/'
    with ZipFile(archive) as zipped:
        files = [i for i in zipped.infolist() if not i.is_dir()]
        names = [i.filename for i in files]
        if len(names) != len(set(names)):
            raise ValueError('压缩包存在重名文件')
        v1_pat = re.escape(root) + r'[1-9][0-9]*号柜/[1-9][0-9]*层/[1-9][0-9]*格/(?:image\.png|record\.json)'
        v2_pat = re.escape(root) + r'[1-9][0-9]*号柜/[1-9][0-9]*层/[1-9][0-9]*格/shelf_[1-9][0-9]*_[1-9][0-9]*_[1-9][0-9]*_(?:rgb\.png|depth\.png|metadata\.json)'
        is_v2 = any(n.endswith('_metadata.json') for n in names)
        pat = v2_pat if is_v2 else v1_pat
        if any(not re.fullmatch(pat, n) for n in names):
            raise ValueError('压缩包包含不符合预期的文件路径')
        info = {i.filename: i for i in files}
        if is_v2:
            records = sorted(n for n in names if n.endswith('_metadata.json'))
            images = {n for n in names if n.endswith('_rgb.png')}
            depths = {n for n in names if n.endswith('_depth.png')}
            if not records or len(records) != len(images) or len(records) != len(depths):
                raise ValueError('RGB图片、Depth图片和采集记录数量不一致')
        else:
            records = sorted(n for n in names if n.endswith('/record.json'))
            images = {n for n in names if n.endswith('/image.png')}
            depths = set()
            if not records or len(records) != len(images):
                raise ValueError('图片和采集记录数量不一致')
        used = set()
        for name in records:
            if info[name].file_size > 1024 * 1024:
                raise ValueError(f'采集记录过大：{name}')
            raw = zipped.read(name)
            record = json.loads(raw.decode('utf-8-sig'))
            values = [record.get(k) for k in ('cabinet', 'layer', 'grid')]
            if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values):
                raise ValueError(f'采集记录库位无效：{name}')
            cabinet, layer, grid = values
            loc = f'{cabinet}.{layer}.{grid}'
            expected = f'{base_date}/{cabinet}号柜/{layer}层/{grid}格/'
            prefix = f'shelf_{cabinet}_{layer}_{grid}'
            expected_record = expected + (f'{prefix}_metadata.json' if is_v2 else 'record.json')
            if name != expected_record or record.get('locationRfid') != prefix:
                raise ValueError(f'采集路径与库位记录不一致：{name}')
            expected_img_file = f'{prefix}_rgb.png' if is_v2 else 'image.png'
            if record.get('archive_date') != base_date or record.get('image_file') != expected_img_file or loc in used:
                raise ValueError(f'采集日期、图片名称或库位有冲突：{name}')
            used.add(loc)
            image_name = expected + expected_img_file
            if image_name not in images or not 0 < info[image_name].file_size <= 30 * 1024 * 1024:
                raise ValueError(f'图片不存在或超过 WebUI 上限：{image_name}')
            image = zipped.read(image_name)
            image_sha = sha(image)
            if image_sha != str(record.get('image_sha256', '')).lower():
                raise ValueError(f'图片 SHA-256 与采集记录不一致：{image_name}')
            with Image.open(io.BytesIO(image)) as img:
                fmt, size = img.format, img.size
                img.verify()
            if fmt != 'PNG' or size[0] * size[1] > 50_000_000:
                raise ValueError(f'图片格式或像素尺寸不受支持：{image_name}')
            entry = {
                'location': loc,
                'image_member': image_name,
                'record_member': name,
                'filename': loc + '.png',
                'record_filename': loc + '.record.json',
                'sha256': image_sha,
                'record_sha256': sha(raw),
                'size': len(image),
                'width': size[0],
                'height': size[1],
            }
            if is_v2:
                expected_depth_file = f'{prefix}_depth.png'
                if record.get('depth_file') != expected_depth_file:
                    raise ValueError(f'Depth 文件名与采集记录不一致：{name}')
                depth_name = expected + expected_depth_file
                if depth_name not in depths or not 0 < info[depth_name].file_size <= 30 * 1024 * 1024:
                    raise ValueError(f'Depth 图片不存在或过大：{depth_name}')
                depth_bytes = zipped.read(depth_name)
                depth_sha = sha(depth_bytes)
                if depth_sha != str(record.get('depth_sha256', '')).lower():
                    raise ValueError(f'Depth SHA-256 与采集记录不一致：{depth_name}')
                dep_arr = cv2.imdecode(np.frombuffer(depth_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
                if dep_arr is None or dep_arr.ndim != 2 or dep_arr.dtype != np.uint16:
                    raise ValueError(f'Depth 图片不是有效的 16UC1 格式：{depth_name}')
                dh, dw = dep_arr.shape
                if (dw, dh) != (int(record.get('depth_width', dw)), int(record.get('depth_height', dh))):
                    raise ValueError(f'Depth 尺寸与采集记录不一致：{depth_name}')
                entry.update({
                    'depth_member': depth_name,
                    'depth_filename': loc + '_depth.png',
                    'depth_sha256': depth_sha,
                    'depth_size': len(depth_bytes),
                    'depth_width': dw,
                    'depth_height': dh,
                    'depth_encoding': str(record.get('depth_encoding', '16UC1')),
                    'depth_unit': str(record.get('depth_unit', 'millimeter')),
                })
            entries.append(entry)
        if images != {e['image_member'] for e in entries}:
            raise ValueError('压缩包中有未匹配采集记录的图片')
        if is_v2 and depths != {e['depth_member'] for e in entries}:
            raise ValueError('压缩包中有未匹配采集记录的 Depth 图片')
    return sorted(entries, key=lambda e: tuple(map(int, e['location'].split('.'))))


def execute(archive, date, dest, entries):
    if dest.exists():
        raise FileExistsError(f'目标已存在，未覆盖：{dest}')
    digest = file_sha(archive)
    dest.mkdir(parents=True)
    with ZipFile(archive) as zipped:
        for e in entries:
            pairs = [
                (e['image_member'], e['filename'], e['sha256']),
                (e['record_member'], e['record_filename'], e['record_sha256']),
            ]
            if 'depth_member' in e:
                pairs.append((e['depth_member'], e['depth_filename'], e['depth_sha256']))
            for member, filename, expected in pairs:
                data = zipped.read(member)
                if sha(data) != expected:
                    raise IOError(f'压缩包在校验后发生变化：{member}')
                with (dest / filename).open('xb') as f:
                    f.write(data)
                if file_sha(dest / filename) != expected:
                    raise IOError(f'写入后校验失败：{filename}')
    if file_sha(archive) != digest:
        raise IOError('导入期间压缩包发生变化，请重新核验')
    index = {'archive': archive.relative_to(ROOT).as_posix(), 'archive_sha256': digest,
             'date': date, 'directory': dest.relative_to(ROOT).as_posix(), 'images': entries}
    with (dest / '图片索引.json').open('x', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('date', help='压缩包标识，格式 YYYY-MM-DD 或 YYYY-MM-DD-N')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}(?:-[0-9]+)?', args.date):
        raise ValueError('日期标识格式必须为 YYYY-MM-DD 或 YYYY-MM-DD-N')
    archive = ROOT / 'data' / (args.date + '.zip')
    dest = ROOT / 'test' / (args.date + '_相机')
    entries = audit(archive, args.date)
    old_index = ROOT / 'test/图片索引.json'
    old = json.loads(old_index.read_text(encoding='utf-8')) if old_index.is_file() else {}
    known = {x['location'] for x in old.get('excel', [])}
    previous = {x['location']: x['sha256'] for x in old.get('camera', [])}
    locations = {x['location'] for x in entries}
    has_depth = sum('depth_member' in e for e in entries)
    summary = {'execute': args.execute, 'images': len(entries), 'depth_images': has_depth, 'records': len(entries),
               'by_layer': dict(Counter(e['location'].split('.')[1] for e in entries)),
               'matches_excel': len(locations & known), 'no_excel_reference': sorted(locations - known),
               'matches_previous_locations': len(locations & previous.keys()),
               'byte_identical_to_previous': sum(previous.get(e['location']) == e['sha256'] for e in entries),
               'image_mib': round(sum(e['size'] + e.get('depth_size', 0) for e in entries) / 1024 / 1024, 1),
               'destination_exists': dest.exists()}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.execute:
        execute(archive, args.date, dest, entries)
        print(f'导入完成：{dest.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    main()
