"""Audit exact workbook cell-image relationships, without modifying the workbook."""
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageOps

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))
from catalog_photos import embedded_cell_images

WORKBOOK = ROOT / 'data/密集库1-8库.xlsx'
OUTPUT = ROOT / 'outputs/latest_workbook_audit'
OUTPUT.mkdir(parents=True, exist_ok=True)
wb = load_workbook(WORKBOOK, read_only=True, data_only=True)
ws = wb['Sheet2']
rows = list(ws.iter_rows(values_only=True))
headers = [str(x or '').strip() for x in rows[0]]
loc_col = headers.index('库位')
images = embedded_cell_images(WORKBOOK, 'Sheet2')
old = json.loads((APP/'lower_shelf_rois.json').read_text(encoding='utf-8'))['locations']
locations = sorted({str(r[loc_col]).strip() for r in rows[1:] if r[loc_col]})
entries = []
thumbs = []
with ZipFile(WORKBOOK) as z:
    for cell, member in sorted(images.items(), key=lambda x: int(x[0][1:])):
        row = int(cell[1:])
        location = str(rows[row-1][loc_col] or '').strip()
        raw = z.read(member)
        digest = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            fmt, size = im.format, im.size
            thumb = ImageOps.exif_transpose(im).convert('RGB')
            thumb.thumbnail((390, 530))
        existing = ROOT / old[location]['image'] if location in old and 'image' in old[location] else None
        same = bool(existing and existing.is_file() and hashlib.sha256(existing.read_bytes()).hexdigest() == digest)
        entries.append({'cell':cell, 'location':location, 'member':member, 'sha256':digest,
                        'format':fmt, 'size':size, 'matches_old_reference':same})
        thumbs.append((location, cell, thumb))
wb.close()
for start in range(0, len(thumbs), 8):
    subset = thumbs[start:start+8]
    sheet = Image.new('RGB',(1600,math.ceil(len(subset)/4)*570),'white')
    draw = ImageDraw.Draw(sheet)
    for i,(location,cell,im) in enumerate(subset):
        x,y = (i%4)*400,(i//4)*570
        draw.text((x+8,y+6),f'{location}  {cell}',fill='black')
        left = x+(400-im.width)//2
        sheet.paste(im,(left,y+30))
        if location in old:
            x1,y1,x2,y2 = old[location]['roi']
            draw.rectangle((left+x1*im.width,y+30+y1*im.height,left+x2*im.width,y+30+y2*im.height),outline='red',width=3)
    sheet.save(OUTPUT/f'page_{start//8+1:02}.jpg',quality=90)
counts=Counter(x['location'] for x in entries)
report={'headers':headers,'item_rows':len(rows)-1,'locations':locations,
        'photo_count':len(entries),'photos_per_location':dict(counts),
        'without_photo':sorted(set(locations)-set(counts)),
        'matches_old':sum(e['matches_old_reference'] for e in entries),'entries':entries}
(OUTPUT/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k != 'entries'},ensure_ascii=False,indent=2))
