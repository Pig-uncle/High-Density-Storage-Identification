import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

APP=Path(__file__).resolve().parents[1]
ROOT=APP.parents[1]
sys.path[:0]=[str(APP),str(APP.parent/'inventory_count_app')]
import photo_change as p
import photo_change_matching as pm


class RelaxedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.image=np.full((200,200,3),100,np.uint8)
        ok,buf=cv2.imencode('.png',self.image)
        self.assertTrue(ok);self.data=buf.tobytes()
        self.roi=[.1,.1,.9,.9]
        self.settings=dict(sam3_model_dir=APP/'missing',mobileclip_model_dir=APP/'missing',device='cpu',
            sam3_prompts='equipment',sam3_threshold=.15,sam3_mask_threshold=.5,sam3_long_side=768,
            min_area_ratio=.002,max_area_ratio=.85,dedupe_iou=.8,dedupe_containment=.98,max_candidates=0)
        self.params=dict(min_ecc=.79,pixel_threshold=35,min_change_fraction=.0015,similarity=.8,movement=.04)

    def test_best_effort_marks_ecc_unverified(self):
        warp=np.array([[1.,0.,2.],[0.,1.,3.]],np.float32)
        with patch.object(p.cv2,'findTransformECC',return_value=(.56,warp)):
            _,_,ecc,info=p.align_best_effort(self.image,self.image,self.roi)
        self.assertIsNone(ecc)
        self.assertFalse(info['trusted']);self.assertEqual(info['method'],'clahe_ecc_unverified')
        self.assertEqual(info['normalized_ecc'],.56)

    def test_failed_ecc_is_explicitly_unregistered(self):
        with patch.object(p.cv2,'findTransformECC',side_effect=cv2.error('failed')):
            _,warp,ecc,info=p.align_best_effort(self.image,self.image,self.roi)
        np.testing.assert_array_equal(warp,np.eye(2,3,dtype=np.float32))
        self.assertIsNone(ecc);self.assertEqual(info['method'],'unregistered_resize')
        self.assertFalse(info['trusted'])

    def test_failed_alignment_runs_models_by_default_but_never_reports_no_change(self):
        mask=np.zeros((200,200),np.uint8);mask[70:120,70:120]=1
        candidate=SimpleNamespace(mask=mask,sam3_score=.9)
        class Engine:
            def __init__(self,*args):self.last_batch_sizes=[2]
            def image_vectors(self,paths,batch_size):return np.tile(np.array([[1.,0.]],np.float32),(len(paths),1))
        identity=np.eye(2,3,dtype=np.float32)
        fail=p.Unreliable('mock ECC low')
        for proceed in (True,False):
            with self.subTest(proceed=proceed), tempfile.TemporaryDirectory(dir=ROOT/'outputs') as folder, \
                 patch.object(p,'RECORDS',Path(folder)), \
                 patch.object(p,'presets',return_value={'2.1.1':{'roi':self.roi}}), \
                 patch.object(p,'validate_known_photo_location'), \
                 patch.object(p,'reference_bytes',return_value=(self.data,{})), \
                 patch.object(p,'align',side_effect=[(self.image,identity,.9),fail]), \
                 patch.object(p,'align_best_effort',return_value=(self.image,identity,None,{'method':'unregistered_resize','trusted':False,'reason':'未配准'})), \
                 patch('photo_change_cache.fingerprint',side_effect=OSError('no cache')), \
                 patch('sam3_concept_adapter.SAM3ConceptAdapter') as sam, \
                 patch('run_text_prompt_count.collect_sam3_candidates',return_value=([candidate],[])) as collect, \
                 patch('run_text_prompt_count.clear_cuda'), \
                 patch('mobileclip_classifier.MobileCLIPClassifier',Engine):
                params={**self.params,'continue_on_unreliable':proceed}
                result=p.run('2.1.1',self.data,self.data,params,SimpleNamespace(**self.settings),lambda _:None)
                self.assertEqual(result['status'],'unreliable')
                if proceed:
                    self.assertTrue(sam.called);self.assertEqual(collect.call_count,2)
                    self.assertFalse(result['comparison_reliable'])
                    self.assertEqual(result['computed_status'],'no_observed_change')
                    self.assertTrue(result['quality_warnings'])
                    self.assertIn('仅供人工参考',result['message'])
                    self.assertIn('correspond_before',result['files'])
                else:
                    self.assertFalse(sam.called)
                    self.assertIn('mock ECC low',result['message'])

    def test_untrusted_alignment_blocks_suspected_movement(self):
        roi=(20,20,180,180)
        changed=np.zeros((200,200),np.uint8)
        changed[40:70,40:70]=255
        changed[40:70,75:105]=255
        vec=np.array([1.,0.],np.float32)
        m1=np.zeros((200,200),np.uint8);m1[40:70,40:70]=1
        m2=np.zeros((200,200),np.uint8);m2[40:70,75:105]=1
        old=[{'id':'before_0000','mask':m1,'box':[40,40,70,70],'center':(55.,55.),'vector':vec,'clipped':False}]
        new=[{'id':'after_0000','mask':m2,'box':[75,40,105,70],'center':(90.,55.),'vector':vec,'clipped':False}]

        trusted=pm.match(old,new,changed,roi,similarity=.8,movement=.04,allow_movement=True)
        self.assertEqual([c['kind'] for c in trusted['changes']],['疑似移动'])

        untrusted=pm.match(old,new,changed,roi,similarity=.8,movement=.04,allow_movement=False)
        self.assertEqual(untrusted['changes'],[])
        self.assertTrue(any('配准未通过' in u['reason'] for u in untrusted['uncertainties']))

        after_img=self.image.copy()
        after_img[40:70,75:105]=240
        before_img=self.image.copy()
        before_img[40:70,40:70]=240
        ok_b,b_buf=cv2.imencode('.png',before_img);self.assertTrue(ok_b)
        ok_a,a_buf=cv2.imencode('.png',after_img);self.assertTrue(ok_a)
        c1=SimpleNamespace(mask=m1,sam3_score=.9)
        c2=SimpleNamespace(mask=m2,sam3_score=.9)
        class Engine:
            def __init__(self,*args):self.last_batch_sizes=[2]
            def image_vectors(self,paths,batch_size):return np.tile(np.array([[1.,0.]],np.float32),(len(paths),1))
        identity=np.eye(2,3,dtype=np.float32)
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as folder, \
             patch.object(p,'RECORDS',Path(folder)), \
             patch.object(p,'presets',return_value={'2.1.1':{'roi':self.roi}}), \
             patch.object(p,'validate_known_photo_location'), \
             patch.object(p,'reference_bytes',return_value=(b_buf.tobytes(),{})), \
             patch.object(p,'align',side_effect=[(before_img,identity,.9),p.Unreliable('mock ECC low')]), \
             patch.object(p,'align_best_effort',return_value=(after_img,identity,None,{'method':'unregistered_resize','trusted':False,'reason':'未配准'})), \
             patch('photo_change_cache.fingerprint',side_effect=OSError('no cache')), \
             patch('sam3_concept_adapter.SAM3ConceptAdapter'), \
             patch('run_text_prompt_count.collect_sam3_candidates',side_effect=[([c1],[]),([c2],[])]), \
             patch('run_text_prompt_count.clear_cuda'), \
             patch('mobileclip_classifier.MobileCLIPClassifier',Engine):
            params={**self.params,'continue_on_unreliable':True}
            result=p.run('2.1.1',b_buf.tobytes(),a_buf.tobytes(),params,SimpleNamespace(**self.settings),lambda _:None)
            self.assertEqual(result['status'],'unreliable')
            self.assertFalse(result['alignment_trusted'])
            self.assertFalse(any(c['kind']=='疑似移动' for c in result['changes']))
            self.assertTrue(any('配准未通过' in u['reason'] for u in result['uncertainties']))


if __name__=='__main__':unittest.main()
