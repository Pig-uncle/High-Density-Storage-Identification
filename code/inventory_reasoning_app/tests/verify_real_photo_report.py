"""Check acceptance outputs without altering them."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
import json

ROOT = Path(__file__).resolve().parents[3]
folder = ROOT / 'outputs/real_photo_acceptance_20261110'
class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.hrefs=[]
    def handle_starttag(self, tag, attrs):
        if tag == 'a': self.hrefs.extend(v for k,v in attrs if k == 'href')
parser=Links()
parser.feed((folder/'index.html').read_text(encoding='utf-8'))
missing=[href for href in parser.hrefs if not (folder/unquote(href)).is_file()]
records=json.loads((folder/'results.json').read_text(encoding='utf-8'))
review=(folder/'人工验收表.md').read_text(encoding='utf-8')
assert len(records)==64 and len({x['location'] for x in records})==64
assert len(parser.hrefs)==136 and not missing, missing
assert sum(line.startswith('| ') and '待核验' in line for line in review.splitlines())==64
print('PASS:',len(records),'records;',len(parser.hrefs),'links; 64 review rows; missing=',len(missing))
