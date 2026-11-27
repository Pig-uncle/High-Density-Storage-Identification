"""Run one real comparison using the newly imported November 11 camera photo."""
import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path[:0] = [str(APP), str(APP.parent/'inventory_count_app')]
import photo_change as photo
import photo_change_cache as cache
import web_app
from accept_entity_compare import verify_record

OUT = ROOT/'outputs/nov11_photo_relaxed_acceptance'
PARAMS = {'min_ecc': .79, 'pixel_threshold': 35, 'min_change_fraction': .0015,
          'similarity': .8, 'movement': .04, 'clip_batch_size': 4}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    photo.RECORDS = OUT/'runs'
    cache.CACHE_ROOT = OUT/'reference_cache'
    old = (ROOT/'test/2026-11-10_相机/6.2.3.png').read_bytes()
    new = (ROOT/'test/2026-11-11_相机/6.2.3.png').read_bytes()
    args = web_app.args_from_config({'sam3_long_side': 1600}, OUT)
    args.log_callback = lambda x: print(x, flush=True)
    result = photo.run('6.2.3', old, new, PARAMS, args, lambda x: print(x, flush=True))
    verify_record(result)
    print('RESULT', json.dumps({'id': result['id'], 'status': result['status'], 'message': result['message'],
        'ecc': result.get('ecc'), 'changes': len(result.get('changes', [])),
        'uncertainties': len(result.get('uncertainties', [])), 'seconds': result['seconds'],
        'candidates':result.get('candidate_counts'), 'alignment':result.get('alignment'),
        'timings':result.get('timings'), 'quality_warnings':result.get('quality_warnings')},
        ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
