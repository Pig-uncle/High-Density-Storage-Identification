"""Check reported records, supporting evidence and local links."""
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[3]
out=ROOT/'outputs/registration_acceptance_20261111'
rows=json.loads((out/'rows.json').read_text(encoding='utf-8'))
summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
negatives=json.loads((out/'negative_pairs.json').read_text(encoding='utf-8'))
class Links(HTMLParser):
    def __init__(self): super().__init__();self.hrefs=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':self.hrefs.extend(v for k,v in attrs if k=='href')
parser=Links();parser.feed((out/'index.html').read_text(encoding='utf-8'))
missing=[x for x in parser.hrefs if not (out/unquote(x)).is_file()]
assert len(rows)==28 and len({r['location'] for r in rows})==28
assert summary['target_count']==20 and summary['newly_registered']==5
assert summary['previous_pass_count']==8 and summary['previous_still_pass']==7
assert summary['model_runs']==5 and len(negatives)==5
assert all((out/'model_runs'/r['model']['id']/'result.json').is_file() for r in rows if 'model'in r)
assert not missing,missing
print('PASS: 28 pairs, 5 model results, 5 negative pairs,',len(parser.hrefs),'valid local links')
