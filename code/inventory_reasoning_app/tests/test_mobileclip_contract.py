import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mobileclip_classifier import MobileCLIPClassifier, normalize, WhiteSquarePad
from PIL import Image
from run_text_prompt_count import white_background_crop, crop_image

class ContractTests(unittest.TestCase):
    def test_white_square_preserves_whole_image(self):
        for width, height in [(40, 200), (200, 40), (41, 200), (40, 40)]:
            original = np.zeros((height, width, 3), dtype=np.uint8)
            original[0, :] = (255, 0, 0)
            original[-1, :] = (0, 0, 255)
            padded = np.asarray(WhiteSquarePad()(Image.fromarray(original)))
            side = max(width, height)
            x, y = (side-width)//2, (side-height)//2
            self.assertEqual(padded.shape, (side, side, 3))
            np.testing.assert_array_equal(padded[y:y+height, x:x+width], original)
            outside = np.ones((side, side), dtype=bool)
            outside[y:y+height, x:x+width] = False
            self.assertTrue(np.all(padded[outside] == 255))

    def test_web_backend_compatibility(self):
        import web_app as web
        from fastapi.testclient import TestClient
        from run_text_prompt_count import Candidate, TextCatalog
        from types import SimpleNamespace
        web.SESSION.config = dict(web.DEFAULT_CONFIG)
        web.SESSION.catalog = TextCatalog([], {}, {})
        web.SESSION.candidates = [Candidate(Path('test.png'),'one','tool',.9,(0,0,2,2),np.ones((2,2)),1.)]
        seen=[]
        def classify(args, catalog, candidates):
            seen.append(args.classifier_type)
            candidates[0].qwen_decision={'is_valid_instance':False,'needs_review':True}
        with patch.object(web,'classify_candidates',side_effect=classify), patch.object(web,'release_cached_models'):
            client=TestClient(web.app)
            payload={'selected_ids':['one'],'config':{'classifier_type':'mobileclip2'}}
            self.assertEqual(client.post('/api/classify',json=payload).status_code,200)
            self.assertEqual(client.post('/api/qwen/classify',json=payload).status_code,200)
        self.assertEqual(seen,['mobileclip2','qwen'])

    def test_masks(self):
        im=np.full((20,30,3),60,np.uint8)
        mask=np.zeros((20,30),np.uint8); mask[0:15,0:2]=1
        white,raw=white_background_crop(im,mask,(0,0,3,15))
        m=crop_image(mask,(0,0,3,15))>0
        self.assertTrue(np.all(white[~m]==255))
        self.assertTrue(np.array_equal(white[m],raw[m]))
        for bad in [np.zeros_like(mask),np.ones((2,2))]:
            with self.assertRaises(ValueError): white_background_crop(im,bad,(0,0,3,15))

    def test_fusion_and_missing(self):
        e=MobileCLIPClassifier.__new__(MobileCLIPClassifier)
        e.iv=np.array([[1.,0.],[0.,0.]])
        e.tv=np.array([[0.,1.],[0.,1.]])
        e.has_image=np.array([True,False])
        e.records=[{'name':'a','spec':'1','prototype_source':'image+text'},{'name':'b','spec':'2','prototype_source':'text_only_missing_reference'}]
        e.image_vector=lambda _:normalize(np.array([1.,1.]))
        r=e.rank('unused',.5)['fusion']
        self.assertAlmostEqual(r[0]['fusion_score'],1.)
        self.assertIsNone(r[1]['image_score'])
        self.assertTrue(np.isfinite(e.rank('unused',1)['fusion'][1]['fusion_score']))
        with self.assertRaises(ValueError): e.rank('unused',2)

    def test_cache_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            e=MobileCLIPClassifier.__new__(MobileCLIPClassifier)
            e.path=Path(d)/'weights'; e.path.write_bytes(b'test')
            e.preprocess='test'; e.log=lambda _:None
            e.text_vector=lambda _:np.array([1.,0.]); e.image_vector=lambda _:np.array([0.,1.])
            rec=[{'name':'a','spec':'s','images':[],'texts':['a'],'prototype_source':'text_only_missing_reference'}]
            with patch('mobileclip_classifier.prototype_records',return_value=rec):
                a=e.prepare(None,Path(d)/'cache'); b=e.prepare(None,Path(d)/'cache')
                self.assertFalse(a['cache_hit']); self.assertTrue(b['cache_hit'])
                rec[0]['texts']=['changed']; c=e.prepare(None,Path(d)/'cache')
                self.assertNotEqual(a['fingerprint'],c['fingerprint'])
                self.assertEqual(c['missing_images'],1)

if __name__=='__main__': unittest.main()
