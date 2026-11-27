import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

APP=Path(__file__).resolve().parents[1]
ROOT=APP.parents[1]
sys.path.insert(0,str(APP))
sys.path.insert(0,str(APP.parent/'inventory_count_app'))
import photo_change
import web_app
from photo_change_visualization import render, PALETTE, UNCERTAIN, UNMATCHED_CHANGE


def candidate(name,box):
    mask=np.zeros((200,300),np.uint8)
    x1,y1,x2,y2=box
    mask[y1:y2,x1:x2]=1
    return {'id':name,'box':list(box),'mask':mask}


class CorrespondenceTests(unittest.TestCase):
    def test_same_pair_has_same_color_and_ambiguous_pair_is_not_claimed(self):
        image=np.zeros((200,300,3),np.uint8)
        old=[candidate('before_0000',(10,40,40,70)),candidate('before_0001',(70,40,100,70)),
             candidate('before_0002',(130,40,160,70))]
        new=[candidate('after_0000',(15,100,45,130)),candidate('after_0001',(75,100,105,130))]
        matches=[{'before_id':'before_0000','after_id':'after_0000','similarity':.9},
                 {'before_id':'before_0001','after_id':'after_0001','similarity':.91}]
        uncertain=[{'reason':'拆分','before_ids':['before_0001'],'after_ids':['after_0001']}]
        changes=[{'kind':'疑似移除','before_id':'before_0002'}]
        left,right,pairs=render(image,image,(0,0,299,199),old,new,matches,uncertain,changes)
        self.assertEqual(len(pairs),1)
        self.assertEqual((pairs[0]['label'],pairs[0]['before_id'],pairs[0]['after_id']),
                         ('P01','before_0000','after_0000'))
        self.assertEqual(tuple(left[69,25]),PALETTE[0])
        self.assertEqual(tuple(right[129,30]),PALETTE[0])
        self.assertEqual(tuple(left[69,85]),UNCERTAIN)
        self.assertEqual(tuple(right[129,90]),UNCERTAIN)
        self.assertEqual(tuple(left[69,145]),UNMATCHED_CHANGE)
        self.assertFalse(image.any())

    def test_mismatched_dimensions_fail(self):
        with self.assertRaises(ValueError):
            render(np.zeros((20,20,3),np.uint8),np.zeros((10,20,3),np.uint8),
                   (0,0,10,10),[],[],[],[],[])

    def test_candidate_contours_and_public_aligned_url(self):
        mask=np.zeros((200,400),np.uint8)
        mask[40:120,80:200]=1
        polys=photo_change._mask_contours_norm(mask,400,200)
        self.assertEqual(len(polys),1)
        self.assertGreaterEqual(len(polys[0]),4)
        self.assertTrue(all(0.<=x<=1. and 0.<=y<=1. for x,y in polys[0]))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path=Path(tmp)
            run_id='20261118_163500_abcdef012345'
            run_dir=tmp_path/run_id
            run_dir.mkdir(parents=True)
            (run_dir/'before.png').write_bytes(b'x')
            (run_dir/'aligned.png').write_bytes(b'y')
            (run_dir/'correspond_before.png').write_bytes(b'z')
            (run_dir/'correspond_after.png').write_bytes(b'w')
            with unittest.mock.patch.object(photo_change,'RECORDS',tmp_path):
                web_app.SESSION.allowed_roots.add(tmp_path.resolve())
                pub=web_app.photo_change_public({
                    'id':run_id,
                    'files':{'before':'before.png','correspond_before':'correspond_before.png','correspond_after':'correspond_after.png'},
                    'candidates':{'before':[],'after':[]},
                })
                self.assertIn('aligned',pub['urls'])
                self.assertTrue(pub['urls']['aligned'].startswith('/api/artifact?path='))

        summary=photo_change._candidate_summary({
            'id':'before_0000','box':[80,40,200,120],'center':(140.0,80.0),
            'crop':Path('before_0000_crop.png'),'mask_file':Path('before_0000_mask.png'),
            'mask':mask,'clipped':False,'score':0.91,'depth_diff_mm':196.0,'same_spot_similarity':0.52,
        },400,200)
        self.assertEqual(summary['box'],[80,40,200,120])
        self.assertEqual(summary['depth_diff_mm'],196.0)
        self.assertEqual(summary['same_spot_similarity'],0.52)
        self.assertEqual(len(summary['contours']),1)


if __name__=='__main__':unittest.main()
