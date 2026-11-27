"""Extract one exact in-workbook photo only as an isolated test fixture."""
import sys
from pathlib import Path
APP=Path(__file__).resolve().parents[1]
ROOT=APP.parents[1]
sys.path.insert(0,str(APP))
import photo_change
data,source=photo_change.reference_bytes('3.2.1')
folder=ROOT/'outputs/latest_workbook_audit'
folder.mkdir(parents=True,exist_ok=True)
(folder/'test_3.2.1.png').write_bytes(data)
print(source)
