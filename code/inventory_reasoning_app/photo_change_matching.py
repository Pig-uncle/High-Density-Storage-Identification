"""Conservative matching of SAM masks. Scores are not inventory probabilities."""
from __future__ import annotations
import math
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def area(item):
    if 'area' not in item:item['area']=int(np.count_nonzero(item['mask']))
    return item['area']


def overlap(a,b):
    ax,ay,bx,by=a['box'];cx,cy,dx,dy=b['box']
    x1,y1,x2,y2=max(ax,cx),max(ay,cy),min(bx,dx),min(by,dy)
    if x2<=x1 or y2<=y1:return 0.,0.
    intersection=int(np.count_nonzero((a['mask'][y1:y2,x1:x2]>0)&(b['mask'][y1:y2,x1:x2]>0)))
    if not intersection:return 0.,0.
    aa,bb=area(a),area(b)
    return intersection/max(1,aa+bb-intersection),intersection/max(1,min(aa,bb))


def dedupe(items):
    """Suppress near-identical masks; never merge a small nested object by size alone."""
    kept=[];duplicates=[]
    for item in sorted(items,key=lambda x:(-float(x.get('score',0)), -area(x))):
        duplicate=None
        for prev in kept:
            iou,containment=overlap(item,prev)
            size_ratio=min(area(item),area(prev))/max(1,max(area(item),area(prev)))
            if iou>=.75 or (containment>=.92 and size_ratio>=.65):
                duplicate=prev;break
        if duplicate is None:kept.append(item)
        else:duplicates.append({'suppressed':item['id'],'kept':duplicate['id']})
    return kept,duplicates


def match(old,new,changed,roi,similarity=.8,movement=.04,min_change_fraction=.0015,*,allow_movement=True):
    """Match local entities first and explicitly flag split/merge ambiguity.

    Only SAM-backed entities appear in changes; raw pixel differences cannot
    independently create an object. Unmatched objects are conservative review
    candidates, not inventory facts.
    """
    x1,y1,x2,y2=roi;diagonal=max(1.,math.hypot(x2-x1,y2-y1));n,m=len(old),len(new)
    scores=(np.stack([x['vector'] for x in old]) @ np.stack([x['vector'] for x in new]).T
            if n and m else np.empty((n,m),dtype=np.float32))
    ious=np.zeros((n,m),np.float32)
    contain=np.zeros((n,m),np.float32);distances=np.zeros((n,m),np.float32)
    for i,a in enumerate(old):
        for j,b in enumerate(new):
            ious[i,j],contain[i,j]=overlap(a,b)
            distances[i,j]=math.dist(a['center'],b['center'])/diagonal
    # A candidate overlapping several similar masks indicates split/merge;
    # consume the whole component as unresolved rather than inventing objects.
    edges=[(i,j) for i in range(n) for j in range(m)
           if ious[i,j]>=.20 and contain[i,j]>=.55 and scores[i,j]>=min(.75,similarity)]
    left={};right={}
    for i,j in edges:left.setdefault(i,set()).add(j);right.setdefault(j,set()).add(i)
    ambiguous_old=set();ambiguous_new=set();uncertainties=[]
    for i,j in edges:
        if len(left[i])<=1 and len(right[j])<=1:continue
        q=[('o',i),('n',j)];seen=set()
        while q:
            side,k=q.pop()
            if (side,k) in seen:continue
            seen.add((side,k))
            if side=='o':q.extend(('n',z) for z in left.get(k,()))
            else:q.extend(('o',z) for z in right.get(k,()))
        oi={k for s,k in seen if s=='o'};nj={k for s,k in seen if s=='n'}
        if oi & ambiguous_old or nj & ambiguous_new:continue
        ambiguous_old.update(oi);ambiguous_new.update(nj)
        uncertainties.append({'reason':'分割粒度不一致，可能是同一物体被拆分或合并',
                              'before_ids':[old[k]['id'] for k in sorted(oi)],
                              'after_ids':[new[k]['id'] for k in sorted(nj)]})
    oi=[i for i in range(n) if i not in ambiguous_old];nj=[j for j in range(m) if j not in ambiguous_new]
    cost=np.full((len(oi)+len(nj),len(oi)+len(nj)),1e3,dtype=float)
    for ii,i in enumerate(oi):
        for jj,j in enumerate(nj):
            if scores[i,j]>=similarity and distances[i,j]<=.20:
                if ious[i,j]<.15 and (old[i].get('depth_static',False) or new[j].get('depth_static',False)):
                    continue
                cost[ii,jj]=.5*(1-float(scores[i,j]))+.3*(1-float(ious[i,j]))+.2*float(distances[i,j])
    for ii in range(len(oi)):cost[ii,len(nj)+ii]=.30
    for jj in range(len(nj)):cost[len(oi)+jj,jj]=.30
    cost[len(oi):,len(nj):]=0
    pairs=list(zip(*linear_sum_assignment(cost))) if len(oi)+len(nj) else []
    used_old=set(ambiguous_old);used_new=set(ambiguous_new);changes=[];matched=[]
    for ii,jj in pairs:
        if ii>=len(oi) or jj>=len(nj) or cost[ii,jj]>=.60:continue
        i,j=oi[ii],nj[jj];used_old.add(i);used_new.add(j);a,b=old[i],new[j]
        matched.append({'before_id':a['id'],'after_id':b['id'],'similarity':round(float(scores[i,j]),4),
                        'mask_iou':round(float(ious[i,j]),4),'center_distance':round(float(distances[i,j]),4)})
        # A moved item needs meaningful displacement, high appearance agreement,
        # no comparably good competitor, and actual pixel-difference evidence.
        alternatives=[float(scores[i,k]) for k in range(m) if k!=j and distances[i,k]<=.20]
        alternatives += [float(scores[k,j]) for k in range(n) if k!=i and distances[k,j]<=.20]
        unique=not alternatives or float(scores[i,j])-max(alternatives)>=.04
        differs=(np.count_nonzero((a['mask']>0)&(changed>0))>=max(20,area(a)*.05) or
                 np.count_nonzero((b['mask']>0)&(changed>0))>=max(20,area(b)*.05))
        same_spot_a=(a.get('depth_static',False) and (a.get('same_spot_similarity') or 0)>=.88)
        same_spot_b=(b.get('depth_static',False) and (b.get('same_spot_similarity') or 0)>=.88)
        if allow_movement and distances[i,j]>movement and ious[i,j]<.3 and scores[i,j]>=.92 and unique and differs and not (same_spot_a and same_spot_b):
            changes.append({'kind':'疑似移动','source':'sam_instance','before_id':a['id'],'after_id':b['id'],
                            'before_box':a['box'],'after_box':b['box'],'similarity':round(float(scores[i,j]),4)})
        elif distances[i,j]>movement and ious[i,j]<.3:
            reason=('配准未通过，不能排除全局相机偏移导致的物体位移' if not allow_movement else
                    '同位置深度与视觉特征均一致，疑似相似物体误配对' if (same_spot_a and same_spot_b) else
                    '物体位置或对应关系不确定')
            uncertainties.append({'reason':reason,'before_ids':[a['id']],'after_ids':[b['id']]})
        # Larger appearance/pixel changes inside a matched mask remain reviewable.
        elif scores[i,j]<.92 and np.count_nonzero((a['mask']>0)&(changed>0))>=max(30,area(a)*.35):
            uncertainties.append({'reason':'已对应物体内部画面差异较大','before_ids':[a['id']],'after_ids':[b['id']]})
    for side,items,opposite,used in [('before',old,new,used_old),('after',new,old,used_new)]:
        for i,item in enumerate(items):
            if i in used:continue
            if item.get('clipped',False):
                uncertainties.append({'reason':'候选被库位边界截断，无法判断是否为完整物体',
                                      side+'_ids':[item['id']]})
                continue
            changed_area=np.count_nonzero((item['mask']>0)&(changed>0))
            any_overlap=any(overlap(item,other)[1]>.25 for other in opposite)
            depth_static=bool(item.get('depth_static',False))
            same_spot_sim=item.get('same_spot_similarity')
            unchanged_in_place=(depth_static and same_spot_sim is not None and same_spot_sim>=.88)
            if not any_overlap and changed_area>=max(30,area(item)*.25) and not unchanged_in_place:
                kind='疑似移除' if side=='before' else '疑似新增'
                entry={'kind':kind,'source':'sam_instance',side+'_id':item['id'],side+'_box':item['box']}
                if 'depth_diff_mm' in item:entry['depth_diff_mm']=item['depth_diff_mm']
                changes.append(entry)
            elif unchanged_in_place:
                uncertainties.append({'reason':'仅单侧分割到，同位置深度与视觉特征一致，疑似单侧漏分割或光线差异',
                                      side+'_ids':[item['id']]})
            else:
                uncertainties.append({'reason':'候选未匹配，可能为遮挡、漏分割或重复候选',
                                      side+'_ids':[item['id']]})
    # Raw image differences are a safety warning only; never draw them as entities.
    coverage_mask=np.zeros_like(changed,dtype=np.uint8)
    for item in old+new:coverage_mask|=(item['mask']>0).astype(np.uint8)
    radius=max(5,min(31,round(diagonal*.006)))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,radius*2+1))
    coverage_mask=cv2.dilate(coverage_mask,kernel)
    residual=(changed>0)&(coverage_mask==0)
    residual_pixels=int(np.count_nonzero(residual));roi_area=max(1,(x2-x1)*(y2-y1))
    return {'changes':changes,'uncertainties':uncertainties,'matches':matched,
            'unsegmented_difference':{'needs_review':residual_pixels/roi_area>=min_change_fraction,
                                      'pixels':residual_pixels,'roi_fraction':round(residual_pixels/roi_area,6)}}


def _coverage_by(fragment, host):
    """Fraction of fragment's mask pixels covered by host's mask."""
    ax, ay, bx, by = fragment['box']
    cx, cy, dx, dy = host['box']
    x1, y1, x2, y2 = max(ax, cx), max(ay, cy), min(bx, dx), min(by, dy)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = int(np.count_nonzero((fragment['mask'][y1:y2, x1:x2] > 0) & (host['mask'][y1:y2, x1:x2] > 0)))
    if not inter:
        return 0.0
    return inter / max(1, area(fragment))


def resolve_secondary_matches(
    matched_result,
    old,
    new,
    roi,
    *,
    sim_threshold: float = 0.82,
    iou_threshold: float = 0.30,
    contain_threshold: float = 0.55,
    same_spot_threshold: float = 0.85,
    fragment_cover_threshold: float = 0.50,
    glare_iou_threshold: float = 0.65,
    glare_sim_threshold: float = 0.65,
    has_depth: bool = False,
    compute_same_spot=None,
):
    """Second-pass resolution for SAM split/merge uncertainties and single-side misses.

    Pass 2A: Within each split/merge uncertainty component, extract high-similarity
             1-to-1 pairs into `matches` (match_stage='secondary') and absorb leftover
             SAM fragments covered >= fragment_cover_threshold by a matched host.
    Pass 2B: Match remaining unmatched before/after single-side candidates with
             high visual similarity + spatial overlap.
    Pass 2C: Absorb remaining single-side fragments covered >= fragment_cover_threshold
             by any matched object, and promote depth-static high same-spot-similarity
             single-side misses into `matches` (match_stage='same_spot').
    """
    x1, y1, x2, y2 = roi
    diagonal = max(1.0, math.hypot(x2 - x1, y2 - y1))
    by_old = {item['id']: item for item in old}
    by_new = {item['id']: item for item in new}

    matches = list(matched_result.get('matches', []))
    for m in matches:
        m.setdefault('match_stage', 'primary')

    matched_hosts = []
    for m in matches:
        if m.get('before_id') in by_old:
            matched_hosts.append(by_old[m['before_id']])
        if m.get('after_id') in by_new:
            matched_hosts.append(by_new[m['after_id']])

    absorbed_ids = set()
    secondary_count = 0
    same_spot_count = 0
    kept_uncertainties = []
    single_before = []
    single_after = []

    def _is_fragment_of_hosts(cand):
        cand_area = area(cand)
        for host in matched_hosts:
            if host['id'] == cand['id']:
                continue
            if _coverage_by(cand, host) >= fragment_cover_threshold and area(host) >= cand_area * 0.85:
                return True
        return False

    def _pair_group(b_items, a_items, max_dist=0.22):
        if not b_items or not a_items:
            return [], list(b_items), list(a_items)
        nb, na = len(b_items), len(a_items)
        cost = np.full((nb + na, nb + na), 1e3, dtype=float)
        meta = {}
        for i, a in enumerate(b_items):
            for j, b in enumerate(a_items):
                sim = float(a['vector'] @ b['vector'])
                iou, cont = overlap(a, b)
                dist = math.dist(a['center'], b['center']) / diagonal
                normal_ok = (
                    sim >= sim_threshold
                    and dist <= max_dist
                    and (iou >= iou_threshold or cont >= contain_threshold)
                )
                glare_ok = (
                    has_depth
                    and bool(a.get('depth_static', False))
                    and bool(b.get('depth_static', False))
                    and iou >= glare_iou_threshold
                    and sim >= glare_sim_threshold
                )
                if normal_ok or glare_ok:
                    cost[i, j] = 0.5 * (1.0 - sim) + 0.3 * (1.0 - iou) + 0.2 * dist
                    meta[(i, j)] = (sim, iou, dist)
        for i in range(nb):
            cost[i, na + i] = 0.65
        for j in range(na):
            cost[nb + j, j] = 0.65
        cost[nb:, na:] = 0.0
        rows_idx, cols_idx = linear_sum_assignment(cost)
        paired = []
        used_b, used_a = set(), set()
        for i, j in zip(rows_idx, cols_idx):
            if i < nb and j < na and (i, j) in meta and cost[i, j] < 0.65:
                sim, iou, dist = meta[(i, j)]
                used_b.add(i)
                used_a.add(j)
                paired.append((b_items[i], a_items[j], sim, iou, dist))
        rem_b = [b_items[i] for i in range(nb) if i not in used_b]
        rem_a = [a_items[j] for j in range(na) if j not in used_a]
        return paired, rem_b, rem_a

    # Pass 2A: Split/merge multi-candidate uncertainties
    for u in matched_result.get('uncertainties', []):
        b_ids = [bid for bid in u.get('before_ids', []) if bid in by_old]
        a_ids = [aid for aid in u.get('after_ids', []) if aid in by_new]
        if b_ids and a_ids and (len(b_ids) + len(a_ids) > 2 or '拆分' in u.get('reason', '')):
            b_items = [by_old[bid] for bid in b_ids]
            a_items = [by_new[aid] for aid in a_ids]
            paired, rem_b, rem_a = _pair_group(b_items, a_items, max_dist=0.22)
            for a, b, sim, iou, dist in paired:
                matches.append({
                    'before_id': a['id'],
                    'after_id': b['id'],
                    'similarity': round(float(sim), 4),
                    'mask_iou': round(float(iou), 4),
                    'center_distance': round(float(dist), 4),
                    'match_stage': 'secondary',
                })
                matched_hosts.extend([a, b])
                secondary_count += 1
            # Absorb fragments covered by matched hosts
            leftover_b = []
            for item in rem_b:
                if _is_fragment_of_hosts(item):
                    absorbed_ids.add(item['id'])
                    item['absorbed_fragment'] = True
                else:
                    leftover_b.append(item)
            leftover_a = []
            for item in rem_a:
                if _is_fragment_of_hosts(item):
                    absorbed_ids.add(item['id'])
                    item['absorbed_fragment'] = True
                else:
                    leftover_a.append(item)
            if leftover_b and not leftover_a:
                for item in leftover_b:
                    single_before.append((item, {'reason': '候选未匹配，可能为遮挡、漏分割或重复候选', 'before_ids': [item['id']]}))
            elif leftover_a and not leftover_b:
                for item in leftover_a:
                    single_after.append((item, {'reason': '候选未匹配，可能为遮挡、漏分割或重复候选', 'after_ids': [item['id']]}))
            elif leftover_b and leftover_a:
                kept_uncertainties.append({
                    'reason': u.get('reason', '分割粒度不一致，可能是同一物体被拆分或合并'),
                    'before_ids': [x['id'] for x in leftover_b],
                    'after_ids': [x['id'] for x in leftover_a],
                })
        elif len(b_ids) == 1 and not a_ids:
            single_before.append((by_old[b_ids[0]], u))
        elif len(a_ids) == 1 and not b_ids:
            single_after.append((by_new[a_ids[0]], u))
        elif (
            len(b_ids) == 1
            and len(a_ids) == 1
            and has_depth
            and overlap(by_old[b_ids[0]], by_new[a_ids[0]])[0] < 0.15
            and (by_old[b_ids[0]].get('depth_static', False) or by_new[a_ids[0]].get('depth_static', False))
        ):
            # Two distinct adjacent depth-stationary items were cross-paired in pass 1;
            # split them so each can undergo independent same-spot verification.
            bi = by_old[b_ids[0]]
            ai = by_new[a_ids[0]]
            matches = [m for m in matches if not (m.get('before_id') == bi['id'] and m.get('after_id') == ai['id'])]
            single_before.append((bi, {'reason': '候选未匹配，可能为遮挡、漏分割或重复候选', 'before_ids': [bi['id']]}))
            single_after.append((ai, {'reason': '候选未匹配，可能为遮挡、漏分割或重复候选', 'after_ids': [ai['id']]}))
        else:
            kept_uncertainties.append(u)

    # Pass 2B: Secondary pairing among remaining single-side candidates
    if single_before and single_after:
        paired, rem_b, rem_a = _pair_group([x[0] for x in single_before], [x[0] for x in single_after], max_dist=0.22)
        b_u_map = {x[0]['id']: x[1] for x in single_before}
        a_u_map = {x[0]['id']: x[1] for x in single_after}
        for a, b, sim, iou, dist in paired:
            matches.append({
                'before_id': a['id'],
                'after_id': b['id'],
                'similarity': round(float(sim), 4),
                'mask_iou': round(float(iou), 4),
                'center_distance': round(float(dist), 4),
                'match_stage': 'secondary',
            })
            matched_hosts.extend([a, b])
            secondary_count += 1
        single_before = [(item, b_u_map[item['id']]) for item in rem_b]
        single_after = [(item, a_u_map[item['id']]) for item in rem_a]

    # Pass 2C: Fragment absorption & same-spot promotion for remaining single-side candidates
    remaining_for_ss = []
    for side, singles in (('before', single_before), ('after', single_after)):
        for item, u in singles:
            if _is_fragment_of_hosts(item):
                absorbed_ids.add(item['id'])
                item['absorbed_fragment'] = True
                continue
            remaining_for_ss.append((side, item, u))

    if compute_same_spot is not None and remaining_for_ss:
        missing_targets = [
            (side, item) for side, item, _ in remaining_for_ss
            if item.get('same_spot_similarity') is None
        ]
        if missing_targets:
            compute_same_spot(missing_targets)

    for side, item, u in remaining_for_ss:
        ss_sim = item.get('same_spot_similarity')
        depth_ok = (not has_depth) or bool(item.get('depth_static', False))
        depth_diff = item.get('depth_diff_mm')
        depth_not_conflicting = (depth_diff is None) or (float(depth_diff) <= 55.0)
        normal_ss = ss_sim is not None and float(ss_sim) >= same_spot_threshold and depth_ok
        visual_fallback_ss = ss_sim is not None and float(ss_sim) >= 0.90 and depth_not_conflicting
        if normal_ss or visual_fallback_ss:
            entry = {
                'before_id': item['id'] if side == 'before' else None,
                'after_id': item['id'] if side == 'after' else None,
                'similarity': round(float(ss_sim), 4),
                'mask_iou': 1.0,
                'center_distance': 0.0,
                'match_stage': 'same_spot',
                'same_spot_side': side,
            }
            matches.append(entry)
            matched_hosts.append(item)
            same_spot_count += 1
        else:
            kept_uncertainties.append(u)

    updated = dict(matched_result)
    updated['matches'] = matches
    updated['uncertainties'] = kept_uncertainties
    updated['secondary_resolution'] = {
        'secondary_matched': secondary_count,
        'same_spot_promoted': same_spot_count,
        'absorbed_fragments': sorted(absorbed_ids),
    }
    return updated
