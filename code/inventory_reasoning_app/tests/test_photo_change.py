import sys
import unittest
import tempfile
import math
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP.parent / 'inventory_count_app'))
import photo_change as p


class PhotoChangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.presets = p.presets()
        cls.roi = cls.presets['2.1.1']['roi']
        cls.before = p.read_image_bytes((p.ROOT / cls.presets['2.1.1']['image']).read_bytes())

    def test_presets_complete_and_files_exist(self):
        self.assertEqual(len(self.presets), 56)
        for location, item in self.presets.items():
            data, source = p.reference_bytes(location)
            self.assertTrue(data)
            self.assertEqual(source['sheet'], 'Sheet2')
            x1,y1,x2,y2 = item['roi']
            self.assertTrue(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1)
        self.assertIn('3.2.1', self.presets)
        self.assertEqual({x for x,v in self.presets.items() if v.get('review_warning')},
                         {'6.2.2','8.2.1','8.2.2','8.2.3','8.2.4'})
        self.assertFalse(any(v.get('unavailable_reason') for v in self.presets.values()))

    def test_reference_binding_fails_closed(self):
        config = __import__('json').loads(p.PRESETS.read_text(encoding='utf-8'))
        path = p.ROOT / config['workbook']; st = path.stat()
        with self.assertRaises(p.Unreliable):
            p._reference_index(str(path),st.st_size,st.st_mtime_ns,'0'*64,config['sheet'])

    def test_same_exposure_and_shift(self):
        im = self.before
        for other in [im.copy(), cv2.convertScaleAbs(im, alpha=1, beta=8),
                      cv2.warpAffine(im, np.float32([[1,0,5],[0,1,4]]), (im.shape[1],im.shape[0]))]:
            aligned, warp, score = p.align(im, other, self.roi)
            self.assertGreater(score, .85)
            _, boxes, _ = p.pixel_changes(im, aligned, self.roi)
            self.assertEqual(boxes, [])

    def test_invalid_and_blurred(self):
        with self.assertRaises(ValueError): p.read_image_bytes(b'garbage')
        with self.assertRaises(p.Unreliable): p.align(self.before, self.before[:,:400], self.roi)
        with self.assertRaises(p.Unreliable): p.align(self.before, np.full_like(self.before,127), self.roi)
        # Similar shelves must not pass solely due to a permissive ECC score.
        other = p.read_image_bytes((p.ROOT / self.presets['2.1.2']['image']).read_bytes())
        with self.assertRaises(p.Unreliable): p.align(self.before, other, self.roi)

    def test_alignment_threshold_boundaries(self):
        def matrix(degrees, dx=0, dy=0):
            angle=math.radians(degrees)
            return np.array([[math.cos(angle),-math.sin(angle),dx], [math.sin(angle),math.cos(angle),dy]],dtype=np.float32)
        height,width=self.before.shape[:2]
        scale=min(1.,800/max(height,width))
        width,height=round(width*scale),round(height*scale)
        with patch.object(p.cv2,'findTransformECC',return_value=(.79,matrix(4.99,dx=width*.079,dy=height*.079))):
            _,_,score=p._align_ecc(self.before,self.before,self.roi)
            self.assertEqual(score,.79)
        with patch.object(p.cv2,'findTransformECC',return_value=(.789,matrix(0))):
            with self.assertRaisesRegex(p.Unreliable,'ECC低于0.79'): p._align_ecc(self.before,self.before,self.roi)
        with patch.object(p.cv2,'findTransformECC',return_value=(.99,matrix(5.01))):
            with self.assertRaisesRegex(p.Unreliable,'旋转超过5°'): p._align_ecc(self.before,self.before,self.roi)
        for dx,dy in [(width*.081,0),(0,height*.081)]:
            with patch.object(p.cv2,'findTransformECC',return_value=(.99,matrix(0,dx=dx,dy=dy))):
                with self.assertRaisesRegex(p.Unreliable,'平移超过8%'): p._align_ecc(self.before,self.before,self.roi)

    def test_known_workbook_photo_cannot_pass_as_another_location(self):
        data,_=p.reference_bytes('2.1.2')
        p.validate_known_photo_location('2.1.2',data)
        with self.assertRaisesRegex(p.Unreliable,'其他库位'):
            p.validate_known_photo_location('2.1.1',data)

    def test_real_feature_fallback_and_large_aspect_guard(self):
        old,_=p.reference_bytes('2.2.3')
        cam_path = p.ROOT / 'data/2026-11-10/2号柜/2层/3格/image.png'
        if not cam_path.is_file():
            cam_path = p.ROOT / 'test/2026-11-10_相机/2.2.3.png'
        new = cam_path.read_bytes()
        details={}
        _,_,ecc=p.align(p.read_image_bytes(old),p.read_image_bytes(new),self.presets['2.2.3']['roi'],details=details)
        self.assertGreaterEqual(ecc,.79)
        self.assertIn(details['method'],('feature','feature_ecc'))
        self.assertGreaterEqual(details['inliers'],25)
        with self.assertRaises(p.Unreliable): p.align(self.before,self.before[:,:400],self.roi)

    def test_known_change_and_outside_scope(self):
        altered = self.before.copy()
        x1,y1,x2,y2 = p.roi_pixels(self.roi, altered.shape)
        cv2.rectangle(altered, (x1+100,y1+100), (x1+220,y1+200), (255,255,255), -1)
        aligned, _, _ = p.align(self.before, altered, self.roi)
        _, boxes, _ = p.pixel_changes(self.before, aligned, self.roi)
        self.assertTrue(boxes)
        self.assertTrue(all(x1 <= b[0] < b[2] <= x2 and y1 <= b[1] < b[3] <= y2 for b in boxes))

    def test_pairing_and_change_labels(self):
        h,w = self.before.shape[:2]
        def item(x,y,v):
            mask = np.zeros((h,w),np.uint8); mask[y:y+60,x:x+60] = 1
            return {'box':[x,y,x+60,y+60], 'center':(x+30,y+30), 'mask':mask, 'vector':np.array(v,dtype=float)}
        a=item(250,700,[1,0,0]); b=item(500,700,[1,0,0]); c=item(750,700,[0,1,0])
        change=((a['mask'] | b['mask'] | c['mask'])*255).astype('uint8')
        result=p.compare_instances([a],[b,c],change,self.roi,self.before.shape,.8,.04)
        self.assertEqual({x['kind'] for x in result},{'疑似移动','疑似新增'})
        result=p.compare_instances([a,c],[b],change,self.roi,self.before.shape,.8,.04)
        self.assertEqual({x['kind'] for x in result},{'疑似移动','疑似移除'})
        fragment=item(250,700,[0,0,1])
        result=p.compare_instances([a],[fragment],change,self.roi,self.before.shape,.8,.04)
        self.assertTrue(all(row['kind'] == '疑似变化' for row in result))

    def test_model_oom_is_unreliable_and_saved(self):
        settings = dict(sam3_model_dir=APP/'missing', mobileclip_model_dir=APP/'missing', device='cpu', sam3_prompts='equipment',
                        sam3_threshold=.15,sam3_mask_threshold=.5,sam3_long_side=768,min_area_ratio=.002,max_area_ratio=.85,
                        dedupe_iou=.8,dedupe_containment=.98,max_candidates=0)
        params=dict(min_ecc=.85,pixel_threshold=35,min_change_fraction=.0015,similarity=.8,movement=.04)
        data=(p.ROOT/self.presets['2.1.1']['image']).read_bytes()
        with tempfile.TemporaryDirectory() as d, patch.object(p,'RECORDS',Path(d)), \
             patch('sam3_concept_adapter.SAM3ConceptAdapter',side_effect=RuntimeError('CUDA out of memory')):
            result=p.run('2.1.1',data,data,params,SimpleNamespace(**settings),lambda _:None)
            self.assertEqual(result['status'],'unreliable')
            self.assertIn('CUDA out of memory',result['message'])
            self.assertTrue((Path(d)/result['id']/'result.json').is_file())

    def test_accepted_clipped_image_keeps_warning_when_unreliable(self):
        settings = dict(sam3_model_dir=APP/'missing', mobileclip_model_dir=APP/'missing', device='cpu', sam3_prompts='equipment',
                        sam3_threshold=.15,sam3_mask_threshold=.5,sam3_long_side=768,min_area_ratio=.002,max_area_ratio=.85,
                        dedupe_iou=.8,dedupe_containment=.98,max_candidates=0)
        params=dict(min_ecc=.85,pixel_threshold=35,min_change_fraction=.0015,similarity=.8,movement=.04)
        data,_=p.reference_bytes('8.2.4')
        with tempfile.TemporaryDirectory() as d, patch.object(p,'RECORDS',Path(d)), \
             patch('sam3_concept_adapter.SAM3ConceptAdapter',side_effect=RuntimeError('CUDA out of memory')):
            result=p.run('8.2.4',data,data,params,SimpleNamespace(**settings),lambda _:None)
            self.assertEqual(result['status'],'unreliable')
            self.assertIn('截断',result['reference_warning'])
            self.assertIn(result['reference_warning'],result['notes'])
            self.assertIn('截断',(Path(d)/result['id']/'result.json').read_text(encoding='utf-8'))


if __name__ == '__main__': unittest.main()
