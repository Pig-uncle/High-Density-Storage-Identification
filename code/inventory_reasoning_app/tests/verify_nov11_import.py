"""Verify imported files and summarize brightness relative to November 10."""
import hashlib
import json
import statistics
from pathlib import Path

from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[3]
DIR = ROOT/'test/2026-11-11_相机'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def brightness(path):
    with Image.open(path) as image:
        image.thumbnail((256, 256))
        return ImageStat.Stat(image.convert('L')).mean[0]


index = json.loads((DIR/'图片索引.json').read_text(encoding='utf-8'))
main = json.loads((ROOT/'test/图片索引.json').read_text(encoding='utf-8'))
assert any(x['index'] == 'test/2026-11-11_相机/图片索引.json' for x in main['additional_camera_sets'])
assert sha(ROOT/index['archive']) == index['archive_sha256']
assert len(index['images']) == len({x['location'] for x in index['images']}) == 64
assert len(list(DIR.glob('*.png'))) == len(list(DIR.glob('*.record.json'))) == 64
before, after = [], []
for row in index['images']:
    image, record = DIR/row['filename'], DIR/row['record_filename']
    assert sha(image) == row['sha256'] and sha(record) == row['record_sha256']
    record_data = json.loads(record.read_text(encoding='utf-8-sig'))
    assert record_data['image_sha256'] == row['sha256']
    previous = ROOT/'test/2026-11-10_相机'/row['filename']
    assert previous.is_file()
    before.append(brightness(previous))
    after.append(brightness(image))
print(json.dumps({'files_and_hashes_verified': len(after), 'matched_locations': len(before),
    'average_gray_0_255': {'nov10': round(statistics.mean(before), 1), 'nov11': round(statistics.mean(after), 1)},
    'nov11_darker_than_nov10': sum(a < b for a, b in zip(after, before)),
    'nov11_mean_gray_below_40': sum(x < 40 for x in after),
    'note': '全图灰度均值仅作客观亮度描述；阈值 40 非质量或模型性能判定标准'},
    ensure_ascii=False, indent=2))
