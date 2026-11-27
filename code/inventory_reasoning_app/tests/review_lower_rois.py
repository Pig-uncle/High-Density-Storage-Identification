"""Render all fixed location ROIs for visual review; never alters source images."""
import json
import io
import math
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))
from photo_change import reference_bytes
data = json.loads((APP / "lower_shelf_rois.json").read_text(encoding="utf-8"))
out = ROOT / "outputs/photo_change_roi_review"
out.mkdir(parents=True, exist_ok=True)
entries = list(data["locations"].items())
for start in range(0, len(entries), 8):
    page = entries[start:start+8]
    sheet = Image.new("RGB", (1600, math.ceil(len(page)/4)*570), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (location, item) in enumerate(page):
        x, y = (index % 4)*400, (index // 4)*570
        data_bytes, _ = reference_bytes(location)
        with Image.open(io.BytesIO(data_bytes)) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.thumbnail((390, 530))
            xx = x + (400-image.width)//2
            sheet.paste(image, (xx, y+30))
            a, b, c, d = item["roi"]
            draw.rectangle((xx+a*image.width, y+30+b*image.height,
                            xx+c*image.width, y+30+d*image.height), outline="red", width=3)
        draw.text((x+8, y+8), location, fill="black")
    sheet.save(out / f"page_{start//8+1}.jpg", quality=92)
print("locations", len(entries), "review", out)
