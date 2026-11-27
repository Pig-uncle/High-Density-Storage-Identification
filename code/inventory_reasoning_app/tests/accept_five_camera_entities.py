"""Run current SAM/entity comparison on five previously rejected camera pairs."""
import html
import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path[:0] = [str(APP), str(APP.parent / 'inventory_count_app')]
import photo_change as photo
import photo_change_cache as cache
import web_app
from accept_entity_compare import verify_record

LONG_SIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
if LONG_SIDE not in (768, 1600):
    raise ValueError('supported acceptance sizes: 768 or 1600')
OUT = ROOT / ('outputs/five_camera_entity_acceptance_20261111' if LONG_SIDE == 1600
              else 'outputs/five_camera_entity_768_acceptance_20261111')
SELECTED = ('2.2.3', '5.2.2', '5.2.3', '6.2.2', '6.2.3')
PARAMS = {'min_ecc': .79, 'pixel_threshold': 35, 'min_change_fraction': .0015,
          'similarity': .8, 'movement': .04, 'clip_batch_size': 4}


def report(rows):
    (OUT / 'results.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    body = []
    for row in rows:
        loc, rid = row['location'], row['id']
        kinds = '、'.join(f'{k} {v}' for k, v in row['kinds'].items()) or '无'
        before = f'runs/{rid}/before.png'
        after = f'runs/{rid}/after.png'
        annotation = f'runs/{rid}/annotation.png'
        link = f'<a href="{annotation}">标注图</a>' if (OUT / annotation).exists() else '无标注图'
        body.append('<tr>' + ''.join(f'<td>{html.escape(str(x))}</td>' for x in
            (loc, row['status'], kinds, row['uncertainties'], row['unsegmented'], row['seconds'], row['peak_mib']))
            + f'<td><a href="../real_photo_acceptance_20261110/previews/{loc}.jpg">双图对照</a> · <a href="{before}">上次原图</a> · <a href="{after}">最新原图</a> · {link} · '
              f'<a href="runs/{rid}/result.json">详细记录</a>'
              + (f'<br>注意：{html.escape(row["reference_warning"])}' if row.get('reference_warning') else '') + '</td></tr>')
    doc = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>五组相机照片实体对比</title>
<style>body{font:16px system-ui;margin:2rem}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}tr:nth-child(even){background:#f6f7f8}</style>
<h1>五组相机照片：SAM 实体对比</h1><p>本次选择过去被拒绝的 20 组中配准优化后通过的全部 5 组；不是随机样本，不能代表其他 15 组。用户没有提供逐件变化真值，提示数不等于真实变化数，无法计算误报率或漏报率。</p>
<p>数据源为最新版工作簿内嵌照片与 data/2026-11-10 中同库位相机照片；SAM 长边 ''' + str(LONG_SIDE) + '''，MobileCLIP 批大小 4，其他阈值为 WebUI 默认值。红绿轮廓来自候选掩码，不代表已确认的完整物体；全部结果须人工核验。</p>
<table><tr><th>库位</th><th>状态</th><th>疑似变化</th><th>待复核组数</th><th>未归属像素差异</th><th>耗时（秒）</th><th>PyTorch峰值（MiB）</th><th>证据</th></tr>''' + ''.join(body) + '</table></html>'
    (OUT / 'index.html').write_text(doc, encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    photo.RECORDS = OUT / 'runs'
    cache.CACHE_ROOT = OUT / 'reference_cache'
    old = json.loads((ROOT / 'outputs/real_photo_acceptance_20261110/results.json').read_text(encoding='utf-8'))
    reg = json.loads((ROOT / 'outputs/registration_acceptance_20261111/rows.json').read_text(encoding='utf-8'))
    results = []
    for location in SELECTED:
        prior = next(x for x in old if x['location'] == location)
        registration = next(x for x in reg if x['location'] == location)
        assert prior['status'] == 'unreliable' and registration['registration'] == 'pass'
        before, _ = photo.reference_bytes(location)
        after_path = ROOT / prior['new_image']
        args = web_app.args_from_config({'sam3_long_side': LONG_SIDE}, OUT)
        args.log_callback = lambda msg: print(msg, flush=True)
        print('START', location, flush=True)
        result = photo.run(location, before, after_path.read_bytes(), PARAMS, args, lambda msg: print(msg, flush=True))
        verify_record(result)
        kinds = {}
        for item in result.get('changes', []):
            kinds[item['kind']] = kinds.get(item['kind'], 0) + 1
        row = {'location': location, 'id': result['id'], 'status': result['status'],
               'message': result['message'], 'kinds': kinds,
               'uncertainties': len(result.get('uncertainties', [])),
               'unsegmented': result.get('unsegmented_difference', {}).get('needs_review'),
               'seconds': result['seconds'], 'peak_mib': result.get('peak_torch_cuda_allocated_mib'),
               'candidates': result.get('candidate_counts'), 'alignment': result.get('alignment'),
               'ecc': result.get('ecc'), 'reference_warning': result.get('reference_warning'),
               'new_image': prior['new_image'], 'reference': prior['reference'],
               'previous_registration': registration['registration']}
        results.append(row)
        report(results)
        print('RESULT', json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
