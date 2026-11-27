import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

APP=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(APP),str(APP.parent/'inventory_count_app')]
import photo_change_cache as cache
from photo_change_matching import dedupe, match, resolve_secondary_matches
from mobileclip_classifier import MobileCLIPClassifier


def item(name,box,vector=(1.,0.),score=.8):
    mask=np.zeros((100,100),np.uint8);x1,y1,x2,y2=box;mask[y1:y2,x1:x2]=1
    v=np.asarray(vector,dtype=np.float32);v/=np.linalg.norm(v)
    return {'id':name,'box':list(box),'mask':mask,'center':((x1+x2)/2,(y1+y2)/2),'score':score,'vector':v}


class MatchingTests(unittest.TestCase):
    def test_duplicate_but_not_small_nested_entity(self):
        large=item('large',(10,10,50,50),score=.9)
        duplicate=item('duplicate',(10,10,50,50),score=.8)
        small=item('small',(20,20,30,30),score=.7)
        kept,removed=dedupe([small,large,duplicate])
        self.assertEqual({x['id'] for x in kept},{'large','small'})
        self.assertEqual(removed,[{'suppressed':'duplicate','kept':'large'}])

    def test_split_is_review_not_new_or_missing(self):
        old=[item('o',(10,10,50,50))]
        new=[item('n1',(10,10,30,50)),item('n2',(30,10,50,50))]
        result=match(old,new,np.zeros((100,100),np.uint8),(0,0,100,100))
        self.assertFalse(result['changes'])
        self.assertEqual(len(result['uncertainties']),1)
        self.assertIn('拆分',result['uncertainties'][0]['reason'])

    def test_far_similar_items_not_forced_to_match(self):
        old=[item('o',(5,5,25,25))];new=[item('n',(70,70,90,90))]
        changed=np.full((100,100),255,np.uint8)
        result=match(old,new,changed,(0,0,100,100))
        self.assertEqual(result['matches'],[])
        self.assertEqual({x['kind'] for x in result['changes']},{'疑似移除','疑似新增'})
        self.assertTrue(all(x['source']=='sam_instance' for x in result['changes']))

    def test_pixel_difference_alone_is_warning_not_object(self):
        changed=np.zeros((100,100),np.uint8);changed[50:70,50:70]=255
        result=match([],[],changed,(0,0,100,100))
        self.assertFalse(result['changes'])
        self.assertTrue(result['unsegmented_difference']['needs_review'])

    def test_clipped_unmatched_entity_is_review_not_addition(self):
        clipped=item('edge',(0,20,20,40));clipped['clipped']=True
        result=match([], [clipped], np.full((100,100),255,np.uint8),(0,0,100,100))
        self.assertFalse(result['changes'])
        self.assertIn('边界截断',result['uncertainties'][0]['reason'])

    def test_stable_object_has_no_change(self):
        result=match([item('o',(20,20,40,40))],[item('n',(20,20,40,40))],
                     np.zeros((100,100),np.uint8),(0,0,100,100))
        self.assertEqual(len(result['matches']),1)
        self.assertFalse(result['changes']);self.assertFalse(result['uncertainties'])

    def test_secondary_resolution_promotes_split_pair_absorbs_fragment_and_same_spot(self):
        # Component with 1 before object + 1 matching after object + 1 small SAM fragment on after
        o1 = item('before_0001', (10, 10, 50, 50), vector=(1.0, 0.0))
        a1 = item('after_0001', (10, 10, 50, 50), vector=(0.98, 0.1))
        a_frag = item('after_0002', (12, 12, 35, 35), vector=(0.95, 0.2))  # 100% covered by a1/o1
        # Single-side missed object with high same-spot similarity & static depth
        o_miss = item('before_0002', (60, 60, 90, 90), vector=(0.0, 1.0))
        o_miss['same_spot_similarity'] = 0.91
        o_miss['depth_static'] = True

        old = [o1, o_miss]
        new = [a1, a_frag]
        raw = match(old, new, np.zeros((100, 100), np.uint8), (0, 0, 100, 100))
        # First pass marks the 3-node component as split/merge and o_miss as unmatched
        self.assertEqual(len(raw['matches']), 0)
        self.assertEqual(len(raw['uncertainties']), 2)

        resolved = resolve_secondary_matches(
            raw, old, new, (0, 0, 100, 100),
            sim_threshold=0.82, iou_threshold=0.30, contain_threshold=0.55,
            same_spot_threshold=0.85, fragment_cover_threshold=0.50, has_depth=True,
        )
        self.assertEqual(len(resolved['uncertainties']), 0)
        self.assertEqual(len(resolved['matches']), 2)
        stages = {m['match_stage'] for m in resolved['matches']}
        self.assertEqual(stages, {'secondary', 'same_spot'})
        self.assertEqual(resolved['secondary_resolution']['secondary_matched'], 1)
        self.assertEqual(resolved['secondary_resolution']['same_spot_promoted'], 1)
        self.assertEqual(resolved['secondary_resolution']['absorbed_fragments'], ['after_0002'])
        self.assertTrue(a_frag.get('absorbed_fragment'))

    def test_clipped_candidate_allowed_in_secondary_same_spot_promotion(self):
        c_ok = item('after_0025', (0, 10, 30, 40), vector=(1.0, 0.0))
        c_ok['clipped'] = True
        c_ok['same_spot_similarity'] = 0.90
        c_ok['depth_static'] = True
        raw = match([], [c_ok], np.zeros((100, 100), np.uint8), (0, 0, 100, 100))
        self.assertEqual(len(raw['uncertainties']), 1)
        resolved = resolve_secondary_matches(raw, [], [c_ok], (0, 0, 100, 100), has_depth=True)
        self.assertEqual(len(resolved['uncertainties']), 0)
        self.assertEqual(len(resolved['matches']), 1)
        self.assertEqual(resolved['matches'][0]['match_stage'], 'same_spot')

    def test_glare_overlap_and_adjacent_stationary_prevention(self):
        # 1) Glare-bleached same object: IoU=1.0, depth_static=True, sim=0.72 -> should pair in secondary
        g_old = item('b_glare', (10, 10, 40, 40), vector=(1.0, 0.0))
        g_new = item('a_glare', (10, 10, 40, 40), vector=(0.72, 0.69))
        g_old['depth_static'] = True
        g_new['depth_static'] = True
        # 2) Two adjacent depth-stationary identical objects (IoU=0.0): must NOT cross-pair in pass 1
        adj_old = item('b_adj', (50, 50, 70, 70), vector=(0.0, 1.0))
        adj_new = item('a_adj', (72, 50, 92, 70), vector=(0.0, 1.0))
        adj_old['depth_static'] = True
        adj_new['depth_static'] = True

        raw = match([g_old, adj_old], [g_new, adj_new], np.zeros((100, 100), np.uint8), (0, 0, 100, 100))
        self.assertEqual(raw['matches'], [])  # adj_old & adj_new were NOT cross-paired

        called = []
        def _fake_ss(targets):
            for side, it in targets:
                called.append((side, it['id']))
                it['same_spot_similarity'] = 0.92

        resolved = resolve_secondary_matches(
            raw, [g_old, adj_old], [g_new, adj_new], (0, 0, 100, 100),
            has_depth=True, compute_same_spot=_fake_ss,
        )
        self.assertEqual(len(resolved['uncertainties']), 0)
        self.assertEqual(len(resolved['matches']), 3)  # 1 glare pair + 2 same-spot promoted
        self.assertEqual({cid for _, cid in called}, {'b_adj', 'a_adj'})

    def test_depth_hole_visual_fallback_and_depth_conflict_guard(self):
        # Glossy surface with depth hole: depth_static=False, depth_diff_mm=7.0, sim=0.93 -> promote
        ok_item = item('b_hole', (10, 10, 40, 40), vector=(1.0, 0.0))
        ok_item['depth_static'] = False
        ok_item['depth_diff_mm'] = 7.0
        # Real depth change conflict: depth_static=False, depth_diff_mm=120.0, sim=0.93 -> must NOT promote
        bad_item = item('b_moved', (60, 60, 90, 90), vector=(0.0, 1.0))
        bad_item['depth_static'] = False
        bad_item['depth_diff_mm'] = 120.0

        raw = match([ok_item, bad_item], [], np.zeros((100, 100), np.uint8), (0, 0, 100, 100))
        def _fake_ss(targets):
            for _, it in targets:
                it['same_spot_similarity'] = 0.93
        resolved = resolve_secondary_matches(
            raw, [ok_item, bad_item], [], (0, 0, 100, 100),
            has_depth=True, compute_same_spot=_fake_ss,
        )
        self.assertEqual(len(resolved['matches']), 1)
        self.assertEqual(resolved['matches'][0]['before_id'], 'b_hole')
        self.assertEqual(len(resolved['uncertainties']), 1)
        self.assertEqual(resolved['uncertainties'][0]['before_ids'], ['b_moved'])


class BatchTests(unittest.TestCase):
    def test_batch_order_equivalence_and_oom_backoff(self):
        class Model:
            def __init__(self):self.sizes=[];self.fail=True
            def encode_image(self,x):
                self.sizes.append(len(x))
                if self.fail and len(x)>2:
                    self.fail=False;raise torch.cuda.OutOfMemoryError('mock')
                z=x[:,0,0,0];return torch.stack((z+1,2*z+1),dim=1)
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for i in range(5):
                path=Path(d)/f'{i}.png';Image.new('RGB',(4,4),(i*30,0,0)).save(path);paths.append(path)
            engine=MobileCLIPClassifier.__new__(MobileCLIPClassifier);engine.device='cpu';engine.log=lambda _:None
            engine.preprocess=lambda im:torch.tensor(np.asarray(im).copy(),dtype=torch.float32).permute(2,0,1)/255
            engine.model=Model()
            batched=engine.image_vectors(paths,batch_size=4)
            self.assertEqual(engine.model.sizes,[4,2,2,1])
            self.assertEqual(engine.last_batch_sizes,[2,2,1])
            singles=np.stack([engine.image_vector(p) for p in paths])
            np.testing.assert_allclose(batched,singles,atol=1e-6)


class CacheTests(unittest.TestCase):
    def test_cache_roundtrip_and_invalidation(self):
        with tempfile.TemporaryDirectory(dir=APP.parents[1]/'outputs') as d:
            root=Path(d);sam=root/'sam';clip=root/'clip';sam.mkdir();clip.mkdir()
            (sam/'model.safetensors').write_bytes(b'sam weights 1')
            (clip/'mobileclip2_s4.pt').write_bytes(b'clip weights 1')
            args=SimpleNamespace(sam3_model_dir=sam,mobileclip_model_dir=clip,sam3_prompts='package',sam3_threshold=.15,
              sam3_mask_threshold=.5,sam3_long_side=768,min_area_ratio=.002,max_area_ratio=.85,dedupe_iou=.8,
              dedupe_containment=.98,max_candidates=0,device='cpu')
            roi=[.1,.1,.9,.9]
            with patch.object(cache,'CACHE_ROOT',root/'cache'):
                key=cache.fingerprint(b'photo-a',roi,args)
                self.assertNotEqual(key,cache.fingerprint(b'photo-b',roi,args))
                self.assertNotEqual(key,cache.fingerprint(b'photo-a',[0,0,1,1],args))
                args.sam3_threshold=.2
                self.assertNotEqual(key,cache.fingerprint(b'photo-a',roi,args));args.sam3_threshold=.15
                obj=item('before_0000',(10,10,30,30));cache.save(key,[obj]);loaded=cache.load(key,(100,100))
                self.assertEqual(loaded[0]['id'],obj['id']);np.testing.assert_array_equal(loaded[0]['mask'],obj['mask'])
                self.assertIsNone(cache.load(key,(101,100)))
                (root/'cache'/f'{key}.npz').write_bytes(b'broken')
                self.assertIsNone(cache.load(key,(100,100)))
                (clip/'mobileclip2_s4.pt').write_bytes(b'changed-weight-value')
                self.assertNotEqual(key,cache.fingerprint(b'photo-a',roi,args))


if __name__=='__main__':unittest.main()
