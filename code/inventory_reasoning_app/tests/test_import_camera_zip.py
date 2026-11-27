import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
import import_camera_zip as importer


class ImportTests(unittest.TestCase):
    def make_zip(self, root, *, bad_hash=False, extra=None):
        image = io.BytesIO()
        Image.new('RGB', (8, 8), (23, 50, 100)).save(image, format='PNG')
        data = image.getvalue()
        record = {'cabinet': 2, 'layer': 1, 'grid': 3, 'locationRfid': 'shelf_2_1_3',
                  'archive_date': '2026-11-11', 'image_file': 'image.png',
                  'image_sha256': 'bad' if bad_hash else importer.sha(data)}
        archive = root / 'data/2026-11-11.zip'
        archive.parent.mkdir(parents=True)
        with ZipFile(archive, 'w') as z:
            z.writestr('2026-11-11/2号柜/1层/3格/image.png', data)
            z.writestr('2026-11-11/2号柜/1层/3格/record.json', json.dumps(record))
            if extra:
                z.writestr(extra, b'bad')
        return archive

    def test_valid_import_and_never_overwrite(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as folder:
            root = Path(folder)
            archive = self.make_zip(root)
            dest = root/'test/2026-11-11_相机'
            entries = importer.audit(archive, '2026-11-11')
            self.assertEqual(entries[0]['location'], '2.1.3')
            old_root = importer.ROOT
            try:
                importer.ROOT = root
                importer.execute(archive, '2026-11-11', dest, entries)
                self.assertEqual(importer.file_sha(dest/'2.1.3.png'), entries[0]['sha256'])
                self.assertEqual(json.loads((dest/'图片索引.json').read_text(encoding='utf-8'))['images'][0]['location'], '2.1.3')
                with self.assertRaises(FileExistsError):
                    importer.execute(archive, '2026-11-11', dest, entries)
            finally:
                importer.ROOT = old_root

    def test_wrong_digest_and_unsafe_path_are_rejected(self):
        for options in ({'bad_hash': True}, {'extra': '../outside.txt'}):
            with self.subTest(options=options), tempfile.TemporaryDirectory(dir=ROOT/'outputs') as folder:
                archive = self.make_zip(Path(folder), **options)
                with self.assertRaises(ValueError):
                    importer.audit(archive, '2026-11-11')


if __name__ == '__main__':
    unittest.main()
