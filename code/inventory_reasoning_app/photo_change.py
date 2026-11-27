"""Conservative fixed-camera photo comparison. Results are review prompts, not stock facts."""
from __future__ import annotations

import json
import hashlib
import math
import time
import uuid
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

APP = Path(__file__).resolve().parent
ROOT = APP.parents[1]
PRESETS = APP / "lower_shelf_rois.json"
RECORDS = ROOT / "outputs/photo_change_runs"
MAX_ROTATION_DEGREES = 5.0
MAX_TRANSLATION_FRACTION = .08


def presets():
    return json.loads(PRESETS.read_text(encoding="utf-8"))["locations"]


def depth_only_presets():
    """Locations (such as Cabinet 1) that have no workbook photo but have camera + depth captures."""
    from depth_roi import get_bay_window
    base = presets()
    extra = {}
    for cab in range(1, 9):
        for lay in (1, 2):
            for grid in range(1, 5):
                loc = f"{cab}.{lay}.{grid}"
                if loc not in base:
                    extra[loc] = {
                        "roi": [round(float(v), 4) for v in get_bay_window(loc)],
                        "depth_only_reference": True,
                        "depth_note": "此库位在 Excel 中无原始参考图，将直接对齐所选两张相机照片并使用 Depth 图分割当前层前景",
                    }
    return extra


def all_presets_with_depth():
    merged = dict(depth_only_presets())
    merged.update(presets())
    return merged


def _decode_depth_bytes(data):
    if not data:
        return None
    if len(data) > 30 * 1024 * 1024:
        raise ValueError("Depth 图片超过 30 MB")
    dep = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if dep is None or dep.ndim != 2:
        raise ValueError("Depth 图片无效或不是单通道深度图")
    return dep.astype(np.uint16)


def _resolve_depth_for_photo(rgb_data, explicit_depth_data=None, location=None):
    """Return (depth_uint16_array, depth_sha256) from explicit upload or camera index SHA-256 lookup."""
    from depth_roi import _camera_sha_lookup, read_depth_image
    rgb_sha = hashlib.sha256(rgb_data).hexdigest()
    hit = _camera_sha_lookup().get(rgb_sha)
    if hit and hit.get("location") and location and hit["location"] != location:
        raise Unreliable(f"图片与已知采集库位 {hit['location']} 一致，与所选库位 {location} 不匹配")
    if explicit_depth_data:
        dep = _decode_depth_bytes(explicit_depth_data)
        return dep, hashlib.sha256(explicit_depth_data).hexdigest()
    if hit and hit.get("depth_path") and Path(hit["depth_path"]).is_file():
        dep_path = Path(hit["depth_path"])
        dep_bytes = dep_path.read_bytes()
        return read_depth_image(dep_path), hashlib.sha256(dep_bytes).hexdigest()
    return None, None


@lru_cache(maxsize=2)
def _reference_index(path_string, size, mtime_ns, expected_hash, sheet):
    """Bind location to an embedded cell through the actual workbook relationships."""
    from catalog_photos import embedded_cell_images
    from openpyxl import load_workbook
    path = Path(path_string)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''): h.update(chunk)
    if h.hexdigest() != expected_hash:
        raise Unreliable('参考表格已变化，固定框须重新核对后才能比较')
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(wb[sheet].iter_rows(values_only=True))
    finally:
        wb.close()
    headers = [str(x or '').strip() for x in rows[0]]
    loc_col = headers.index('库位')
    cell_images = embedded_cell_images(path, sheet)
    index = {}
    for cell, member in cell_images.items():
        row = int(''.join(c for c in cell if c.isdigit()))
        loc = str(rows[row-1][loc_col] or '').strip()
        if not loc or loc in index: raise Unreliable(f'参考照片库位为空或重复：{cell}')
        index[loc] = (cell, member)
    return index


def reference_bytes(location):
    config = json.loads(PRESETS.read_text(encoding='utf-8'))
    path = (ROOT / config['workbook']).resolve()
    if ROOT.resolve() not in path.parents: raise Unreliable('参考表格路径无效')
    stat = path.stat()
    index = _reference_index(str(path), stat.st_size, stat.st_mtime_ns, config['workbook_sha256'], config['sheet'])
    if location not in index: raise Unreliable(f'表格中没有库位 {location} 的唯一参考照片')
    cell, member = index[location]
    with ZipFile(path) as archive:
        data = archive.read(member)
    return data, {'workbook':config['workbook'], 'sheet':config['sheet'], 'cell':cell,
                  'workbook_sha256':config['workbook_sha256']}


@lru_cache(maxsize=2)
def _known_photo_digests(path_string, size, mtime_ns, expected_hash, sheet):
    index=_reference_index(path_string,size,mtime_ns,expected_hash,sheet)
    matches={}
    with ZipFile(path_string) as archive:
        for location,(_,member) in index.items():
            digest=hashlib.sha256(archive.read(member)).hexdigest()
            matches.setdefault(digest,set()).add(location)
    return matches


def validate_known_photo_location(location, data):
    """Reject only byte-identical known photos from a different location."""
    config=json.loads(PRESETS.read_text(encoding='utf-8'))
    path=(ROOT/config['workbook']).resolve(); stat=path.stat()
    index=_known_photo_digests(str(path),stat.st_size,stat.st_mtime_ns,config['workbook_sha256'],config['sheet'])
    found=index.get(hashlib.sha256(data).hexdigest())
    if found and location not in found:
        raise Unreliable(f'图片与表格中其他库位原图完全一致（{", ".join(sorted(found))}），请核对库位')


def roi_pixels(roi, shape):
    h, w = shape[:2]
    x1, y1, x2, y2 = roi
    return (round(x1*w), round(y1*h), round(x2*w), round(y2*h))


class Unreliable(ValueError):
    pass


def _align_ecc(before, after, roi, min_ecc=.79):
    h, w = before.shape[:2]
    ah, aw = after.shape[:2]
    if min(h, w, ah, aw) < 100 or abs((w/h)/(aw/ah)-1) > .005:
        raise Unreliable("两张照片尺寸过小或宽高比例不一致")
    scale = min(1., 800/max(w, h))
    size = (round(w*scale), round(h*scale))
    a = cv2.resize(before, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(after, size, interpolation=cv2.INTER_AREA)
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    if min(cv2.Laplacian(a, cv2.CV_64F).var(), cv2.Laplacian(b, cv2.CV_64F).var()) < 15:
        raise Unreliable("图片过于模糊，无法可靠比较")
    mask = np.full(a.shape, 255, np.uint8)
    x1, y1, x2, y2 = roi_pixels(roi, a.shape)
    mask[y1:y2, x1:x2] = 0
    if np.count_nonzero(mask) < mask.size * .25:
        raise Unreliable("固定背景区域不足，无法可靠配准")
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        score, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6), mask, 5)
    except cv2.error as exc:
        raise Unreliable("固定背景配准失败，照片可能不是同一机位") from exc
    angle = abs(math.degrees(math.atan2(float(warp[1, 0]), float(warp[0, 0]))))
    dx = abs(float(warp[0,2])) / size[0]
    dy = abs(float(warp[1,2])) / size[1]
    reasons = []
    if not math.isfinite(score) or score < min_ecc: reasons.append(f'ECC低于{min_ecc:.2f}')
    if not math.isfinite(angle) or angle > MAX_ROTATION_DEGREES: reasons.append(f'旋转超过{MAX_ROTATION_DEGREES:g}°')
    if not math.isfinite(dx) or not math.isfinite(dy) or dx > MAX_TRANSLATION_FRACTION or dy > MAX_TRANSLATION_FRACTION:
        reasons.append(f'平移超过{MAX_TRANSLATION_FRACTION:.0%}')
    if reasons:
        raise Unreliable(f"配准超限：{'、'.join(reasons)}（ECC={score:.3f}，旋转={angle:.2f}°，横移={dx:.1%}，纵移={dy:.1%}）")
    warp[:, 2] /= scale
    resized = cv2.resize(after, (w, h), interpolation=cv2.INTER_LINEAR)
    aligned = cv2.warpAffine(resized, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return aligned, warp, float(score)


def _align_feature_fallback(before, after, roi, min_ecc, allow_glare_sift=False, background_mask=None):
    """Similarity features + optional ECC refinement; failures remain failures.

    Matrices map before -> resized-after, matching the existing inverse-warp
    convention. Thresholds are experimental and not calibrated probabilities.
    """
    h,w=before.shape[:2]
    ah,aw=after.shape[:2]
    if min(h,w,ah,aw)<100 or abs((w/h)/(aw/ah)-1)>.035:
        raise Unreliable('两张照片画幅差异过大')
    scale=min(1.,1000/max(h,w)); size=(round(w*scale),round(h*scale))
    a=cv2.resize(before,size,interpolation=cv2.INTER_AREA)
    b=cv2.resize(after,size,interpolation=cv2.INTER_AREA)
    ga=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY); gb=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    if min(cv2.Laplacian(ga,cv2.CV_64F).var(),cv2.Laplacian(gb,cv2.CV_64F).var())<15:
        raise Unreliable('图片过于模糊')
    if background_mask is not None and background_mask.shape[:2]==(h,w):
        mask=cv2.resize((background_mask>0).astype(np.uint8)*255,size,interpolation=cv2.INTER_NEAREST)
        min_bg_fraction=.14
    else:
        mask=np.full(ga.shape,255,np.uint8)
        min_bg_fraction=.25
    x1,y1,x2,y2=roi_pixels(roi,ga.shape);mask[y1:y2,x1:x2]=0
    if np.count_nonzero(mask)<mask.size*min_bg_fraction: raise Unreliable('固定背景区域不足')
    if not hasattr(cv2,'SIFT_create'): raise Unreliable('当前 OpenCV 不支持 SIFT')
    sift=cv2.SIFT_create(nfeatures=4500,contrastThreshold=.025)
    ka,da=sift.detectAndCompute(ga,mask);kb,db=sift.detectAndCompute(gb,None)
    if da is None or db is None: raise Unreliable('缺少背景特征')
    pairs=cv2.BFMatcher().knnMatch(da,db,k=2)
    good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.74*n.distance]
    if len(good)<25: raise Unreliable('匹配特征数量不足')
    src=np.float32([ka[m.queryIdx].pt for m in good]);dst=np.float32([kb[m.trainIdx].pt for m in good])
    matrix, inlier=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=3000,confidence=.995,refineIters=20)
    if matrix is None or inlier is None: raise Unreliable('背景特征不能形成一致的变换')
    selected=inlier.reshape(-1).astype(bool); count=int(selected.sum())
    hull=cv2.convexHull(src[selected]) if count>=3 else None
    coverage=cv2.contourArea(hull)/(size[0]*size[1]) if hull is not None else 0
    if count<25 or count/len(good)<.14 or coverage<.025:
        raise Unreliable('背景特征一致性或覆盖范围不足')
    initial_predictions=cv2.transform(src[selected,None,:],matrix)[:,0,:]
    initial_error=float(np.median(np.linalg.norm(initial_predictions-dst[selected],axis=1)))
    initial=cv2.warpAffine(gb,matrix,size,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    edgea=cv2.Canny(ga,60,150);edgeb=cv2.Canny(initial,60,150)
    distance=cv2.distanceTransform(255-edgeb,cv2.DIST_L2,3)
    select=(edgea>0)&(mask>0)
    edge_score=float((distance[select]<3).mean()) if select.any() else 0
    if edge_score<.55: raise Unreliable('货架背景边缘对齐不足')
    try:
        direct=float(cv2.computeECC(ga,initial,mask))
    except cv2.error:
        direct=float('-inf')
    candidates=[]
    if math.isfinite(direct): candidates.append((direct,matrix,'feature',initial_error))
    try:
        ecc,refined=cv2.findTransformECC(ga,gb,matrix.astype(np.float32),cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,120,1e-6),mask,5)
        predictions=cv2.transform(src[selected,None,:],refined)[:,0,:]
        feature_error=float(np.median(np.linalg.norm(predictions-dst[selected],axis=1)))
        if math.isfinite(ecc) and feature_error<=6: candidates.append((float(ecc),refined,'feature_ecc',feature_error))
    except cv2.error:
        pass
    strong_sift = (
        allow_glare_sift and count >= 80 and (count / len(good)) >= .20
        and coverage >= .12 and edge_score >= .55 and initial_error <= 2.5
    )
    def _accept_candidate(score, warp, method, feature_error, eff_min_ecc):
        if score < eff_min_ecc:
            return None
        linear=warp[:,:2]; singular=np.linalg.svd(linear,compute_uv=False)
        angle=abs(math.degrees(math.atan2(float(linear[1,0]),float(linear[0,0]))))
        cx,cy=size[0]/2,size[1]/2
        center=linear@np.array([cx,cy])+warp[:,2]
        dx=abs(float(center[0]-cx))/size[0];dy=abs(float(center[1]-cy))/size[1]
        if (np.linalg.det(linear)<=0 or min(singular)<.88 or max(singular)>1.12 or
            abs(singular[0]-singular[1])>.04 or angle>MAX_ROTATION_DEGREES or
            dx>MAX_TRANSLATION_FRACTION or dy>MAX_TRANSLATION_FRACTION):
            return None
        valid=cv2.warpAffine(np.ones(gb.shape,np.uint8),warp,size,flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
        if valid[y1:y2,x1:x2].size==0 or float(valid[y1:y2,x1:x2].mean())<.98:
            return None
        full=np.asarray(warp,dtype=np.float64).copy();full[:,2]/=scale
        resized=cv2.resize(after,(w,h),interpolation=cv2.INTER_LINEAR)
        aligned=cv2.warpAffine(resized,full,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        return aligned,full,float(score),{'method':method,'inliers':count,'matches':len(good),
            'coverage':round(float(coverage),4),'edge_agreement':round(edge_score,4),'feature_error_px_at_1000':round(feature_error,3),
            'center_translation':[round(dx,4),round(dy,4)],'aspect_ratio_delta':round(abs((w/h)/(aw/ah)-1),4)}

    for score,warp,method,feature_error in sorted(candidates,key=lambda x:x[0],reverse=True):
        res = _accept_candidate(score,warp,method,feature_error,min_ecc)
        if res is not None:
            return res
    if strong_sift:
        for score,warp,method,feature_error in sorted(candidates,key=lambda x:x[0],reverse=True):
            res = _accept_candidate(score,warp,method + '_fg_pending',feature_error,max(.65, min_ecc - .15))
            if res is not None:
                return res
    raise Unreliable(f'特征定位后仍未同时满足 ECC≥{min_ecc:.2f}、几何及可见范围条件')


def _ecc_feature_support(before,after,roi,warp):
    """Check the actual ECC transform against distributed background features."""
    h,w=before.shape[:2]; scale=min(1.,1000/max(h,w));size=(round(w*scale),round(h*scale))
    ga=cv2.cvtColor(cv2.resize(before,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    gb=cv2.cvtColor(cv2.resize(after,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    mask=np.full(ga.shape,255,np.uint8);x1,y1,x2,y2=roi_pixels(roi,ga.shape);mask[y1:y2,x1:x2]=0
    if not hasattr(cv2,'SIFT_create'): raise Unreliable('当前 OpenCV 不支持背景特征核验')
    sift=cv2.SIFT_create(nfeatures=4500,contrastThreshold=.025)
    ka,da=sift.detectAndCompute(ga,mask);kb,db=sift.detectAndCompute(gb,None)
    if da is None or db is None: raise Unreliable('背景特征不足，无法核验对齐')
    pairs=cv2.BFMatcher().knnMatch(da,db,k=2)
    good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.74*n.distance]
    if len(good)<25: raise Unreliable('背景特征匹配不足，不能仅凭 ECC 放行')
    src=np.float32([ka[m.queryIdx].pt for m in good]);dst=np.float32([kb[m.trainIdx].pt for m in good])
    small=np.asarray(warp,dtype=np.float64).copy();small[:,2]*=scale
    predicted=cv2.transform(src[:,None,:],small)[:,0,:]
    selected=np.linalg.norm(predicted-dst,axis=1)<5
    count=int(selected.sum());hull=cv2.convexHull(src[selected]) if count>=3 else None
    coverage=cv2.contourArea(hull)/(size[0]*size[1]) if hull is not None else 0
    if count<25 or count/len(good)<.10 or coverage<.025:
        raise Unreliable('ECC 与背景特征位置不一致，不能可靠比较')
    return {'inliers':count,'matches':len(good),'coverage':round(float(coverage),4)}


def _depth_alignment_masks(before, before_roi_res):
    """Build floor-excluded and far-rack-excluded background masks for SIFT fallback."""
    if before_roi_res is None:
        return []
    h, w = before.shape[:2]
    no_floor = np.full((h, w), 255, np.uint8)
    no_floor[round(.84 * h):, :] = 0
    masks = []
    dep = getattr(before_roi_res, 'aligned_depth', None)
    if dep is not None and dep.shape[:2] == (h, w):
        max_fg = float(getattr(before_roi_res, 'max_fg_mm', None) or 2300.0)
        no_floor_far = no_floor.copy()
        no_floor_far[dep > max(2650.0, max_fg + 350.0)] = 0
        if np.count_nonzero(no_floor_far) >= int(.20 * h * w):
            masks.append(no_floor_far)
    masks.append(no_floor)
    return masks


def align(before, after, roi, min_ecc=.79, *, details=None, allow_glare_sift=False, fallback_masks=None):
    try:
        aligned,warp,score=_align_ecc(before,after,roi,min_ecc)
        identical=before.shape==after.shape and np.array_equal(before,after)
        evidence={} if identical else _ecc_feature_support(before,after,roi,warp)
        if details is not None: details.update(method='ecc_euclidean',identical_images=bool(identical),**evidence)
        return aligned,warp,score
    except Unreliable as original:
        candidates = [None] + list(fallback_masks or [])
        last_fallback = None
        for bg_mask in candidates:
            try:
                aligned,warp,score,info=_align_feature_fallback(
                    before,after,roi,min_ecc,allow_glare_sift=allow_glare_sift,background_mask=bg_mask
                )
                if details is not None:
                    details.update(info)
                    if bg_mask is not None:
                        details['depth_bg_masked'] = True
                return aligned,warp,score
            except (Unreliable,cv2.error) as fallback:
                last_fallback = fallback
        raise Unreliable(f'{original}；特征配准未通过：{last_fallback}') from last_fallback


def _refine_foreground_parallax(before, after, warp, before_roi_res, after_aligned_depth=None, min_ecc=.79, *, fallback_roi_res=None):
    """Compensate small 3D parallax between rear racks and the target foreground bay."""
    h, w = before.shape[:2]
    ah, aw = after.shape[:2]
    if before_roi_res is not None:
        roi_mask = before_roi_res.roi_mask
        before_dep = before_roi_res.aligned_depth
        bay_window = before_roi_res.bay_window
    elif fallback_roi_res is not None:
        raw_after_mask = cv2.resize(fallback_roi_res.roi_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        roi_mask = cv2.warpAffine(raw_after_mask, np.asarray(warp, dtype=np.float64), (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        before_dep = None
        bay_window = fallback_roi_res.bay_window
    else:
        return None
    if roi_mask.shape[:2] != (h, w) or np.count_nonzero(roi_mask) < 200:
        return None
    fg_mask = (roi_mask > 0)
    if after_aligned_depth is not None and before_dep is not None and before_dep.shape[:2] == (h, w):
        dep_resized = cv2.resize(after_aligned_depth, (w, h), interpolation=cv2.INTER_NEAREST)
        dep_warped = cv2.warpAffine(dep_resized, np.asarray(warp, dtype=np.float64), (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        static_depth = fg_mask & (before_dep > 0) & (dep_warped > 0) & (
            np.abs(before_dep.astype(np.int32) - dep_warped.astype(np.int32)) <= 150
        )
        if np.count_nonzero(static_depth) >= max(200, int(0.30 * np.count_nonzero(fg_mask))):
            fg_mask = static_depth
    sc = min(1.0, 800.0 / max(h, w))
    sz = (max(1, round(w * sc)), max(1, round(h * sc)))
    gb = cv2.cvtColor(cv2.resize(before, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ga = cv2.cvtColor(cv2.resize(cv2.resize(after, (w, h), interpolation=cv2.INTER_LINEAR), sz, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    w_small = np.asarray(warp, dtype=np.float32).copy()
    w_small[:, 2] *= sc
    ga_bg = cv2.warpAffine(ga, w_small, sz, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    m_small = cv2.resize(fg_mask.astype(np.uint8) * 255, sz, interpolation=cv2.INTER_NEAREST)
    if np.count_nonzero(m_small) < 100:
        return None
    try:
        fg_ecc, d_trans = cv2.findTransformECC(
            gb, ga_bg, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), m_small, 5
        )
    except cv2.error:
        return None
    ddx = float(d_trans[0, 2]) / sc
    ddy = float(d_trans[1, 2]) / sc
    if not math.isfinite(fg_ecc) or fg_ecc < min_ecc or abs(ddx) > .02 * w or abs(ddy) > .02 * h:
        return None
    w_3x3 = np.vstack([np.asarray(warp, dtype=np.float64), [0.0, 0.0, 1.0]])
    t_3x3 = np.array([[1.0, 0.0, ddx], [0.0, 1.0, ddy], [0.0, 0.0, 1.0]], dtype=np.float64)
    warp_fg = (w_3x3 @ t_3x3)[:2, :]
    resized_after = cv2.resize(after, (w, h), interpolation=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.ones((h, w), np.uint8), warp_fg, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    bx1, by1, bx2, by2 = bay_window
    bay_valid = valid[by1:by2, bx1:bx2]
    if bay_valid.size == 0 or float(bay_valid.mean()) < .95:
        return None
    aligned_fg = cv2.warpAffine(resized_after, warp_fg, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return aligned_fg, warp_fg, float(fg_ecc), (round(ddx, 2), round(ddy, 2))


def align_best_effort(before, after, roi):
    """Attempt exposure-normalized ECC, otherwise explicitly use identity.

    This is only for diagnostic model execution; it does not establish that
    either the camera position or the resulting comparison is reliable.
    """
    h, w = before.shape[:2]
    resized = cv2.resize(after, (w, h), interpolation=cv2.INTER_LINEAR)
    scale = min(1., 800/max(w, h))
    size = (max(1, round(w*scale)), max(1, round(h*scale)))
    identity = np.eye(2, 3, dtype=np.float32)
    details = {'method': 'unregistered_resize', 'trusted': False,
               'reason': '未能可靠配准，使用缩放后的原始位置'}
    if min(size) < 32:
        return resized, identity, None, details
    a = cv2.cvtColor(cv2.resize(before, size), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(resized, size), cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8))
    mask = np.full(a.shape, 255, np.uint8)
    x1,y1,x2,y2 = roi_pixels(roi, a.shape)
    mask[y1:y2,x1:x2] = 0
    try:
        score, warp = cv2.findTransformECC(clahe.apply(a), clahe.apply(b), identity.copy(),
            cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6), mask, 5)
        # Only reject numerical or extreme geometry that cannot produce a useful image.
        if not math.isfinite(score) or not np.isfinite(warp).all() or abs(warp[0,2]) > size[0] or abs(warp[1,2]) > size[1]:
            return resized, identity, None, details
        warp[:,2] /= scale
        aligned = cv2.warpAffine(resized, warp, (w,h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return aligned, warp, None, {'method':'clahe_ecc_unverified','trusted':False,
            'reason':'曝光增强后尝试配准，结果未通过原始配准核验', 'normalized_ecc':round(float(score),4)}
    except cv2.error:
        return resized, identity, None, details


def _dual_depth_illumination_filter(before, aligned, outside, before_depth, after_depth, threshold, delta, warp=None):
    """Filter local glare, specular highlight desaturation, and narrow epipolar parallax
    where aligned dual-depth images confirm no 3D surface change."""
    h, w = before.shape[:2]
    s = min(1.0, 480.0 / max(h, w))
    sw, sh = max(32, round(w * s)), max(32, round(h * s))
    a_s = cv2.resize(before, (sw, sh), interpolation=cv2.INTER_AREA)
    b_s = cv2.resize(aligned, (sw, sh), interpolation=cv2.INTER_AREA)
    sc_s = cv2.resize((~outside).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    da_s = cv2.resize(before_depth, (sw, sh), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    db_s = cv2.resize(after_depth, (sw, sh), interpolation=cv2.INTER_NEAREST).astype(np.int32)

    la_s = cv2.cvtColor(a_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    lb_s = cv2.cvtColor(b_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    raw_max_L = np.maximum(la_s[:, :, 0], lb_s[:, :, 0])
    raw_max_rgb = np.maximum(a_s.max(axis=2), b_s.max(axis=2)).astype(np.float32)
    lb_s[:, :, 0] = np.clip(lb_s[:, :, 0] - float(delta), 0, 255)
    ga_s = cv2.cvtColor(a_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb_s = cv2.cvtColor(b_s, cv2.COLOR_BGR2GRAY).astype(np.float32)

    if warp is not None:
        cx, cy = w / 2.0, h / 2.0
        warp_arr = np.asarray(warp, dtype=np.float64)
        c2 = warp_arr[:, :2] @ np.array([cx, cy]) + warp_arr[:, 2]
        lat_shift = abs(float(c2[0] - cx)) / max(1, w)
    else:
        lat_shift = 0.0
    extra_rx = min(7, max(2, round(lat_shift * sw * 0.28))) if lat_shift > 0.02 else 2

    r_d = 2
    valid_a, valid_b = (da_s > 0), (db_s > 0)
    db_p = np.pad(db_s, ((r_d, r_d), (extra_rx, extra_rx)), mode='edge')
    vb_p = np.pad(valid_b, ((r_d, r_d), (extra_rx, extra_rx)), mode='edge')
    min_dz = np.full((sh, sw), 9999, dtype=np.int32)
    dmax_b = np.zeros((sh, sw), dtype=np.int32)
    dmin_b = np.full((sh, sw), 99999, dtype=np.int32)
    for dy in range(-r_d, r_d + 1):
        for dx in range(-extra_rx, extra_rx + 1):
            sub_d = db_p[r_d + dy:r_d + dy + sh, extra_rx + dx:extra_rx + dx + sw]
            sub_v = vb_p[r_d + dy:r_d + dy + sh, extra_rx + dx:extra_rx + dx + sw]
            ok = valid_a & sub_v
            min_dz = np.minimum(min_dz, np.where(ok, np.abs(da_s - sub_d), 9999))
            if abs(dx) <= 3:
                dmax_b = np.maximum(dmax_b, np.where(sub_v, sub_d, 0))
                dmin_b = np.minimum(dmin_b, np.where(sub_v, sub_d, 99999))

    da_p = np.pad(da_s, 3, mode='edge')
    va_p = np.pad(valid_a, 3, mode='edge')
    damax = np.zeros((sh, sw), dtype=np.int32)
    damin = np.full((sh, sw), 99999, dtype=np.int32)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            sd = da_p[3 + dy:3 + dy + sh, 3 + dx:3 + dx + sw]
            sv = va_p[3 + dy:3 + dy + sh, 3 + dx:3 + dx + sw]
            damax = np.maximum(damax, np.where(sv, sd, 0))
            damin = np.minimum(damin, np.where(sv, sd, 99999))

    depth_3d_chg = valid_a & (min_dz > 85) & (min_dz < 9000)
    depth_cliff = (
        ((dmax_b - np.where(dmin_b < 90000, dmin_b, dmax_b)) > 200) |
        ((damax - np.where(damin < 90000, damin, damax)) > 200)
    )
    if lat_shift > 0.02:
        depth_cliff = cv2.dilate(depth_cliff.astype(np.uint8), np.ones((3, extra_rx * 2 + 1), np.uint8)) > 0

    k = (11, 11)
    mu_a = cv2.boxFilter(ga_s, -1, k)
    std_a = np.sqrt(np.maximum(cv2.boxFilter(ga_s * ga_s, -1, k) - mu_a * mu_a, 0.0))
    a_rgb_f = a_s.astype(np.float32) + 8.0
    a_unit = a_rgb_f / np.maximum(np.linalg.norm(a_rgb_f, axis=2, keepdims=True), 1.0)
    b_rgb_f = b_s.astype(np.float32) + 8.0
    b_unit = b_rgb_f / np.maximum(np.linalg.norm(b_rgb_f, axis=2, keepdims=True), 1.0)

    r_p = 1
    rx_loop = max(r_p, extra_rx if lat_shift > 0.02 else 2)
    gb_p = np.pad(gb_s, ((r_p, r_p), (rx_loop, rx_loop)), mode='edge')
    lb_p = np.pad(lb_s, ((r_p, r_p), (rx_loop, rx_loop), (0, 0)), mode='edge')
    bu_p = np.pad(b_unit, ((r_p, r_p), (rx_loop, rx_loop), (0, 0)), mode='edge')
    raw_min_dl = np.full((sh, sw), 999.0, dtype=np.float32)
    raw_min_dc = np.full((sh, sw), 999.0, dtype=np.float32)
    max_zncc = np.full((sh, sw), -1.0, dtype=np.float32)
    max_cos = np.full((sh, sw), -1.0, dtype=np.float32)
    for dy in range(-r_p, r_p + 1):
        for dx in range(-rx_loop, rx_loop + 1):
            is_core = (abs(dx) <= r_p)
            gb_sh = gb_p[r_p + dy:r_p + dy + sh, rx_loop + dx:rx_loop + dx + sw]
            mu_bs = cv2.boxFilter(gb_sh, -1, k)
            std_bs = np.sqrt(np.maximum(cv2.boxFilter(gb_sh * gb_sh, -1, k) - mu_bs * mu_bs, 0.0))
            z = (cv2.boxFilter(ga_s * gb_sh, -1, k) - mu_a * mu_bs) / np.maximum(std_a * std_bs, 1e-4)
            sub_l = lb_p[r_p + dy:r_p + dy + sh, rx_loop + dx:rx_loop + dx + sw]
            dl_px = np.abs(la_s[:, :, 0] - sub_l[:, :, 0])
            dc_px = np.maximum(np.abs(la_s[:, :, 1] - sub_l[:, :, 1]), np.abs(la_s[:, :, 2] - sub_l[:, :, 2]))
            sub_bu = bu_p[r_p + dy:r_p + dy + sh, rx_loop + dx:rx_loop + dx + sw]
            cos_px = np.sum(a_unit * sub_bu, axis=2)
            allow = is_core | depth_cliff
            max_zncc = np.where(allow, np.maximum(max_zncc, z), max_zncc)
            raw_min_dl = np.where(allow, np.minimum(raw_min_dl, dl_px), raw_min_dl)
            raw_min_dc = np.where(allow, np.minimum(raw_min_dc, dc_px), raw_min_dc)
            max_cos = np.where(allow, np.maximum(max_cos, cos_px), max_cos)

    static_ok = ~depth_3d_chg
    glare_texture = static_ok & (max_zncc >= 0.42) & (raw_min_dc <= 28.0)
    glare_blowout = static_ok & (
        ((raw_max_L >= 216.0) & (raw_min_dc <= 20.0) & (std_a < 25.0)) |
        (valid_a & (min_dz <= 70) & (raw_max_rgb >= 242.0) & (max_cos >= 0.94))
    )
    if lat_shift > 0.02:
        epi_margin = max(2, round(lat_shift * sw * 0.25))
        border_erosion = cv2.erode(sc_s.astype(np.uint8), np.ones((1, epi_margin * 2 + 1), np.uint8)) == 0
        parallax_disocclusion = (~depth_3d_chg & border_erosion)
    else:
        parallax_disocclusion = np.zeros((sh, sw), dtype=bool)
    shift_ok = static_ok & (np.maximum(raw_min_dl, raw_min_dc) <= float(threshold))
    keep_s = sc_s & ~shift_ok & ~glare_texture & ~glare_blowout & ~parallax_disocclusion
    return cv2.resize(keep_s.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)


def pixel_changes(before, aligned, roi, threshold=35, min_fraction=.0015, scope_mask=None,
                  before_depth=None, after_depth=None, warp=None):
    h, w = before.shape[:2]
    x1, y1, x2, y2 = roi_pixels(roi, before.shape)
    # Estimate exposure shift from fixed background, not from the changed shelf.
    if scope_mask is not None and scope_mask.shape[:2] == (h, w) and np.any(scope_mask > 0):
        outside = ~(scope_mask > 0)
        active_area = int(np.count_nonzero(scope_mask > 0))
    else:
        outside = np.ones((h, w), bool)
        outside[y1:y2, x1:x2] = False
        active_area = (x2 - x1) * (y2 - y1)
    a = cv2.cvtColor(before, cv2.COLOR_BGR2LAB).astype(np.int16)
    b = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.int16)
    delta = np.median((b[:, :, 0]-a[:, :, 0])[outside]) if np.any(outside) else 0.0
    b[:, :, 0] = np.clip(b[:, :, 0]-delta, 0, 255)
    diff = np.max(np.abs(a-b), axis=2).astype(np.uint8)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    changed = (diff > threshold).astype(np.uint8)*255
    changed[outside] = 0
    if (
        before_depth is not None and after_depth is not None
        and before_depth.shape[:2] == (h, w) and after_depth.shape[:2] == (h, w)
    ):
        changed = changed & _dual_depth_illumination_filter(
            before, aligned, outside, before_depth, after_depth, threshold, delta, warp=warp
        )
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))
    contours, _ = cv2.findContours(changed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum = max(20, active_area * min_fraction)
    boxes = []
    filtered = np.zeros_like(changed)
    for c in contours:
        if cv2.contourArea(c) >= minimum:
            x, y, bw, bh = cv2.boundingRect(c)
            boxes.append([x, y, x+bw, y+bh])
            cv2.drawContours(filtered, [c], -1, 255, cv2.FILLED)
    return filtered, boxes, float(delta)


def overlaps_change(mask, changed):
    return bool(np.count_nonzero((mask > 0) & (changed > 0)) >= max(20, np.count_nonzero(mask)*.03))


def compare_instances(old, new, changed, roi, shape, similarity, movement):
    """One-to-one conservative correspondences; ambiguous matches remain generic."""
    from scipy.optimize import linear_sum_assignment
    x1,y1,x2,y2 = roi_pixels(roi, shape)
    diagonal = math.hypot(x2-x1, y2-y1)
    n, m = len(old), len(new)
    cost = np.full((n+m, n+m), 1e3)
    if n and m:
        for i, a in enumerate(old):
            for j, b in enumerate(new):
                score = float(a['vector'] @ b['vector'])
                dist = math.dist(a['center'], b['center'])/diagonal
                if score >= similarity:
                    cost[i,j] = (1-score)*.65 + min(dist, 1)*.35
    for i in range(n): cost[i,m+i] = .35
    for j in range(m): cost[n+j,j] = .35
    cost[n:,m:] = 0
    pairs = [] if not n+m else list(zip(*linear_sum_assignment(cost)))
    matched_old, matched_new, changes = set(), set(), []
    for i,j in pairs:
        if i >= n or j >= m or cost[i,j] >= .7: continue
        matched_old.add(i); matched_new.add(j)
        a,b = old[i],new[j]
        dist = math.dist(a['center'], b['center'])/diagonal
        if dist > movement and (overlaps_change(a['mask'], changed) or overlaps_change(b['mask'], changed)):
            alternatives = sorted([cost[i,k] for k in range(m) if k != j] + [cost[k,j] for k in range(n) if k != i])
            kind = '疑似变化' if alternatives and alternatives[0] - cost[i,j] < .03 else '疑似移动'
            changes.append({'kind':kind, 'before_box':a['box'], 'after_box':b['box'], 'similarity':round(float(a['vector'] @ b['vector']),4)})
    for side, items, opposite, matched, kind in [('before',old,new,matched_old,'疑似移除'),('after',new,old,matched_new,'疑似新增')]:
        for i,item in enumerate(items):
            if i not in matched and overlaps_change(item['mask'],changed):
                # Re-segmentation of an object already present can create an unmatched
                # fragment; overlap makes the direction intrinsically ambiguous.
                ambiguous = any(np.count_nonzero(item['mask'] & other['mask']) / max(1,np.count_nonzero(item['mask'])) > .25 for other in opposite)
                changes.append({'kind':'疑似变化' if ambiguous else kind, side+'_box':item['box']})
    return changes


def save_image(path, image):
    ok, buf = cv2.imencode('.png', image)
    if not ok: raise OSError('无法保存图片')
    path.write_bytes(buf.tobytes())


def read_image_bytes(data):
    if not data or len(data) > 30*1024*1024:
        raise ValueError('图片为空或超过 30 MB')
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[0]*image.shape[1] > 50_000_000:
        raise ValueError('图片无效或分辨率超过限制')
    return image


def _sam_items(candidates,side,shape,scope,warp=None):
    h,w=shape; items=[];invalid=[]
    for index,cand in enumerate(candidates):
        mask=np.asarray(cand.mask)
        if mask.ndim!=2 or not mask.size:
            invalid.append(f'{side}_{index:04d}:invalid_mask');continue
        mask=(mask>0).astype(np.uint8)
        if side=='after':
            mask=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
            mask=cv2.warpAffine(mask,warp,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
        if mask.shape!=(h,w) or not mask.any():
            invalid.append(f'{side}_{index:04d}:empty_or_wrong_size');continue
        total=int(mask.sum());inside=int((mask*scope).sum())
        if inside/total<.5:continue
        # Keep the full SAM mask even when part of the object extends past the ROI boundary
        # so tall/edge items are not truncated before feature extraction and matching.
        ys,xs=np.where(mask)
        if not len(xs):
            invalid.append(f'{side}_{index:04d}:empty_roi');continue
        box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
        items.append({'id':f'{side}_{index:04d}','mask':mask,'box':box,'center':((box[0]+box[2])/2,(box[1]+box[3])/2),
                      'score':float(cand.sam3_score),'clipped':inside<total*.98})
    return items,invalid


def _candidate_assets(items,image,folder):
    from run_text_prompt_count import white_background_crop,crop_image
    for item in items:
        crop,_=white_background_crop(image,item['mask'],tuple(item['box']))
        item['crop']=folder/(item['id']+'_crop.png')
        item['mask_file']=folder/(item['id']+'_mask.png')
        save_image(item['crop'],crop)
        save_image(item['mask_file'],crop_image(item['mask'],tuple(item['box']))*255)


def _annotate_item_depth_stats(item, before_depth, after_depth):
    """Attach millimeter depth-consistency stats between aligned before/after depths."""
    mask = item['mask'] > 0
    if not np.any(mask):
        return
    if int(np.count_nonzero(mask)) > 400:
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if int(np.count_nonzero(eroded)) >= 80:
            mask = eroded
    da = before_depth[mask].astype(np.int32)
    db = after_depth[mask].astype(np.int32)
    both = (da > 0) & (db > 0)
    valid_frac = float(both.mean())
    zero_delta = abs(float((da == 0).mean()) - float((db == 0).mean()))
    if not both.any():
        item['depth_static'] = False
        return
    abs_dz = np.abs(da[both] - db[both])
    med_dz = float(np.median(abs_dz))
    gt85_frac = float((abs_dz > 85).mean())
    item['depth_diff_mm'] = round(med_dz, 1)
    item['depth_static'] = bool(
        valid_frac >= .40 and zero_delta < .22 and med_dz <= 55.0 and gt85_frac < .22
    )


def _verify_same_spot_with_clip(changes, old, new, before, aligned, folder, engine, batch_size, log, *, uncertainties=None, require_depth_static=True):
    """Compute MobileCLIP similarity at the identical mask on the opposite frame for suspect items."""
    from run_text_prompt_count import white_background_crop
    by_before = {x['id']: x for x in old}
    by_after = {x['id']: x for x in new}
    targets = []
    seen = set()
    for change in (changes or []):
        pairs = []
        if 'before_id' in change and change['before_id'] in by_before:
            pairs.append((by_before[change['before_id']], aligned))
        if 'after_id' in change and change['after_id'] in by_after:
            pairs.append((by_after[change['after_id']], before))
        for item, opp_image in pairs:
            if item['id'] in seen or item.get('same_spot_similarity') is not None:
                continue
            if require_depth_static and not item.get('depth_static', False):
                continue
            seen.add(item['id'])
            targets.append((item, opp_image))
    for u in (uncertainties or []):
        b_ids = [bid for bid in u.get('before_ids', []) if bid in by_before]
        a_ids = [aid for aid in u.get('after_ids', []) if aid in by_after]
        if len(b_ids) == 1 and not a_ids:
            item = by_before[b_ids[0]]
            if item['id'] not in seen and item.get('same_spot_similarity') is None:
                if not require_depth_static or item.get('depth_static', False):
                    seen.add(item['id'])
                    targets.append((item, aligned))
        elif len(a_ids) == 1 and not b_ids:
            item = by_after[a_ids[0]]
            if item['id'] not in seen and item.get('same_spot_similarity') is None:
                if not require_depth_static or item.get('depth_static', False):
                    seen.add(item['id'])
                    targets.append((item, before))
    if not targets:
        return False
    temp_paths = []
    try:
        for idx, (item, opp_image) in enumerate(targets):
            crop, _ = white_background_crop(opp_image, item['mask'], tuple(item['box']))
            temp_path = folder / f"_same_spot_{idx:03d}_{item['id']}.png"
            save_image(temp_path, crop)
            temp_paths.append(temp_path)
        vectors = engine.image_vectors(temp_paths, batch_size=batch_size)
        if len(vectors) != len(targets) or not np.isfinite(vectors).all():
            return False
        for (item, _), vec in zip(targets, vectors):
            item['same_spot_similarity'] = round(float(item['vector'] @ vec), 4)
        log(f'同位深度与视觉核验完成：复核 {len(targets)} 个静止疑点')
        return True
    except Exception as exc:
        log(f'同位视觉核验跳过：{exc}')
        return False
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)


def _mask_outline(canvas,item,color,index):
    mask=(item['mask']>0).astype(np.uint8)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas,contours,-1,color,3)
    x,y=item['box'][:2]
    cv2.putText(canvas,str(index),(x,max(20,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.8,color,2)


def _mask_contours_norm(mask, w, h):
    """Extract lightweight normalized exterior polygon contours for SVG visualization."""
    if mask is None or w <= 0 or h <= 0:
        return []
    u8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    eps = max(1.5, 0.0022 * max(w, h))
    min_area = max(16.0, 0.00003 * w * h)
    polys = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < min_area and polys:
            continue
        approx = cv2.approxPolyDP(c, eps, True)
        if len(approx) < 3:
            continue
        polys.append([[round(float(pt[0]) / w, 4), round(float(pt[1]) / h, 4)] for pt in approx[:, 0, :]])
        if len(polys) >= 4:
            break
    return polys


def _candidate_summary(item, w, h):
    """Serialize one SAM candidate with lightweight contour coordinates for interactive UI."""
    entry = {
        'id': item['id'],
        'box': item['box'],
        'center': [round(float(item['center'][0]), 1), round(float(item['center'][1]), 1)],
        'crop': item['crop'].name,
        'mask': item['mask_file'].name,
        'clipped': bool(item.get('clipped', False)),
        'contours': _mask_contours_norm(item['mask'], w, h),
    }
    for key in ('score', 'depth_diff_mm', 'depth_static', 'same_spot_similarity',
                'absorbed_fragment',
                'category_name', 'category_score', 'category_visual_score',
                'category_low_confidence', 'category_same_location', 'category_top3'):
        if key in item and item[key] is not None:
            entry[key] = round(float(item[key]), 4) if isinstance(item[key], float) else item[key]
    return entry


_RESIDENT_SAM3: dict[str, object] = {}


def _acquire_resident_sam3(adapter_cls, model_dir, device):
    if not (isinstance(adapter_cls, type) and hasattr(adapter_cls, 'to_device')):
        return adapter_cls(model_dir=str(model_dir), device=device), False
    key = str(Path(model_dir).resolve())
    model = _RESIDENT_SAM3.get(key)
    if model is not None and isinstance(model, adapter_cls):
        model.to_device(device)
        return model, True
    model = adapter_cls(model_dir=str(model_dir), device=device)
    _RESIDENT_SAM3[key] = model
    return model, True


def _release_resident_sam3(model, is_resident):
    if is_resident and model is not None and hasattr(model, 'to_device'):
        model.to_device('cpu')


def run(location, before_data, after_data, params, args, log=print, *, before_depth_data=None, after_depth_data=None):
    from run_text_prompt_count import collect_sam3_candidates, clear_cuda
    from sam3_concept_adapter import SAM3ConceptAdapter
    from mobileclip_classifier import MobileCLIPClassifier, acquire_resident_mobileclip, release_resident_mobileclip
    import photo_change_cache as reference_cache
    from photo_change_matching import dedupe, match, resolve_secondary_matches
    from depth_roi import compute_depth_roi, get_bay_window
    start = time.monotonic()
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    all_presets = presets()
    if location not in all_presets:
        extra_presets = depth_only_presets()
        if location in extra_presets:
            all_presets = {**extra_presets, **all_presets}
        else:
            raise ValueError('此库位没有已核定的固定框')
    if all_presets[location].get('unavailable_reason'):
        raise ValueError('无法可靠比较：' + all_presets[location]['unavailable_reason'])
    params=dict(params)
    continue_unreliable=params.get('continue_on_unreliable',True)
    if not isinstance(continue_unreliable,bool):
        raise ValueError('继续处理选项必须为布尔值')
    params['continue_on_unreliable']=continue_unreliable
    use_depth_roi=bool(params.get('use_depth_roi',True))
    params['use_depth_roi']=use_depth_roi
    batch_size=params.get('clip_batch_size',4)
    if not isinstance(batch_size,int) or isinstance(batch_size,bool) or not 1<=batch_size<=32:
        raise ValueError('MobileCLIP 批大小必须为 1 至 32')
    params['clip_batch_size']=batch_size
    before, after = read_image_bytes(before_data), read_image_bytes(after_data)
    for key, lo, hi in [('min_ecc',.5,1),('pixel_threshold',5,100),('min_change_fraction',.0001,.1),('similarity',0,1),('movement',.005,.5)]:
        if not math.isfinite(params[key]) or not lo <= params[key] <= hi: raise ValueError(f'{key} 超出允许范围')
    roi = list(all_presets[location]['roi'])
    RECORDS.mkdir(parents=True, exist_ok=True)
    folder = RECORDS / (time.strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:12])
    folder.mkdir()
    # Preserve byte-for-byte originals; extension is immaterial to imdecode.
    (folder/'before.original').write_bytes(before_data)
    (folder/'after.original').write_bytes(after_data)
    save_image(folder/'before.png', before); save_image(folder/'after.png', after)
    result = {'id':folder.name, 'location':location, 'created_at':time.strftime('%Y-%m-%d %H:%M:%S'),
        'roi':roi, 'params':params, 'status':'unreliable', 'changes':[],
        'sam_settings':{key:getattr(args,key) for key in ('sam3_prompts','sam3_threshold','sam3_mask_threshold','sam3_long_side','min_area_ratio','max_area_ratio','dedupe_iou','dedupe_containment','max_candidates')},
        'alignment_limits':{'max_rotation_degrees':MAX_ROTATION_DEGREES, 'max_translation_fraction':MAX_TRANSLATION_FRACTION},
        'models':{'sam':'SAM3', 'image_features':'MobileCLIP2-S4'},
        'files':{'before':'before.png','after':'after.png','before_original':'before.original','after_original':'after.original'},
        'pipeline_version':'sam_entity_batch_v1','timings':{},
        'notes':['阈值未经真实场景校准，所有提示均需人工复核；分割遗漏不代表物品不存在。','固定框可能包含邻层或截断高件，请核对预览。']}
    warning = all_presets[location].get('review_warning')
    if warning:
        result['reference_warning'] = warning
        result['notes'].append(warning)
    try:
        stage=time.monotonic()
        quality_warnings=[]
        before_dep, before_dep_sha = _resolve_depth_for_photo(before_data, before_depth_data, location) if use_depth_roi else (None, None)
        after_dep, after_dep_sha = _resolve_depth_for_photo(after_data, after_depth_data, location) if use_depth_roi else (None, None)
        depth_active = (before_dep is not None) or (after_dep is not None)
        workbook_present = (ROOT / json.loads(PRESETS.read_text(encoding='utf-8'))['workbook']).is_file()
        if workbook_present or not depth_active:
            validate_known_photo_location(location,before_data)
            validate_known_photo_location(location,after_data)
        if depth_active:
            roi = [round(float(v), 4) for v in get_bay_window(location)]
            result['roi'] = roi
        if all_presets[location].get('depth_only_reference') or depth_active:
            reference_ecc = None
            reference_details = {
                'method': 'depth_roi_no_workbook_reference' if all_presets[location].get('depth_only_reference') else 'depth_roi_camera_frame',
                'trusted': True,
            }
            result['reference'] = None
        else:
            reference_data, result['reference'] = reference_bytes(location)
            reference = cv2.imdecode(np.frombuffer(reference_data,np.uint8),cv2.IMREAD_COLOR)
            if reference is None: raise Unreliable('库位参考照片不可用')
            reference_details={}
            try:
                _, _, reference_ecc = align(reference, before, all_presets[location]['roi'], params['min_ecc'],details=reference_details)
            except Unreliable as exc:
                if not continue_unreliable: raise Unreliable(f'表格参考图与上次照片：{exc}') from exc
                reference_ecc=None
                reference_details={'method':'unverified','trusted':False}
                quality_warnings.append(f'表格参考图与上次照片：{exc}')
                log('参考图核验未通过，继续处理（结果仅供复核）')
        alignment_details={}
        before_roi_pre = compute_depth_roi(before, before_dep, location=location) if (depth_active and before_dep is not None) else None
        after_roi_pre = compute_depth_roi(after, after_dep, location=location) if (depth_active and after_dep is not None) else None
        fallback_masks = _depth_alignment_masks(before, before_roi_pre) if (depth_active and before_roi_pre is not None) else None
        try:
            aligned, warp, ecc = align(
                before, after, roi, params['min_ecc'], details=alignment_details,
                allow_glare_sift=depth_active, fallback_masks=fallback_masks,
            )
            if alignment_details.get('method', '').endswith('_fg_pending'):
                fg_ok = None
                if before_roi_pre is not None or after_roi_pre is not None:
                    fg_ok = _refine_foreground_parallax(
                        before, after, warp, before_roi_pre,
                        after_aligned_depth=after_roi_pre.aligned_depth if after_roi_pre is not None else None,
                        min_ecc=params['min_ecc'],
                        fallback_roi_res=after_roi_pre,
                    )
                if fg_ok is None:
                    raise Unreliable(f'强眩光特征配准未能通过前景区域 ECC≥{params["min_ecc"]:.2f} 复核')
                aligned, warp, fg_ecc, delta_px = fg_ok
                alignment_details['method'] = alignment_details['method'].removesuffix('_fg_pending')
                alignment_details['foreground_ecc'] = round(fg_ecc, 4)
                alignment_details['foreground_parallax_px'] = list(delta_px)
                ecc = max(float(ecc or 0.0), fg_ecc)
            elif depth_active and (before_roi_pre is not None or after_roi_pre is not None) and not alignment_details.get('identical_images'):
                fg_ok = _refine_foreground_parallax(
                    before, after, warp, before_roi_pre,
                    after_aligned_depth=after_roi_pre.aligned_depth if after_roi_pre is not None else None,
                    min_ecc=params['min_ecc'],
                    fallback_roi_res=after_roi_pre,
                )
                if fg_ok is not None:
                    aligned, warp, fg_ecc, delta_px = fg_ok
                    alignment_details['foreground_ecc'] = round(fg_ecc, 4)
                    alignment_details['foreground_parallax_px'] = list(delta_px)
        except Unreliable as exc:
            if not continue_unreliable: raise Unreliable(f'上次照片与最新照片：{exc}') from exc
            quality_warnings.append(f'上次照片与最新照片：{exc}')
            aligned,warp,ecc,alignment_details=align_best_effort(before,after,roi)
            log(f'配准未通过，继续 SAM 和图像特征处理：{alignment_details["reason"]}')
        alignment_trusted = (ecc is not None) and (alignment_details.get('trusted', True) is not False)
        h,w=before.shape[:2]
        ah,aw=after.shape[:2]
        depth_scope_mask = None
        depth_cache_sha = None
        if depth_active:
            from depth_roi import DepthRoiResult, prepare_soft_masked_image
            if after_dep is not None:
                after_roi_res = after_roi_pre if after_roi_pre is not None else compute_depth_roi(after, after_dep, location=location)
            else:
                before_roi_tmp = before_roi_pre if before_roi_pre is not None else compute_depth_roi(before, before_dep, location=location)
                dep_to_after = cv2.warpAffine(before_roi_tmp.aligned_depth, warp, (w, h), flags=cv2.INTER_NEAREST)
                dep_to_after = cv2.resize(dep_to_after, (aw, ah), interpolation=cv2.INTER_NEAREST)
                mask_to_after = cv2.warpAffine(before_roi_tmp.roi_mask, warp, (w, h), flags=cv2.INTER_NEAREST)
                mask_to_after = cv2.resize(mask_to_after, (aw, ah), interpolation=cv2.INTER_NEAREST)
                after_roi_res = DepthRoiResult(
                    location=before_roi_tmp.location, layer=before_roi_tmp.layer, depth_path=None,
                    bay_window=before_roi_tmp.bay_window, bay_window_norm=before_roi_tmp.bay_window_norm,
                    roi_bbox=before_roi_tmp.roi_bbox, roi_mask=mask_to_after, aligned_depth=dep_to_after,
                    front_mm=before_roi_tmp.front_mm, max_fg_mm=before_roi_tmp.max_fg_mm,
                    fg_pixel_ratio=float(np.count_nonzero(mask_to_after)) / max(1, ah * aw),
                    masked_rgb=prepare_soft_masked_image(after, mask_to_after, aligned_depth=dep_to_after, max_fg_mm=before_roi_tmp.max_fg_mm),
                )
            after_mask_in_before = cv2.warpAffine(
                cv2.resize(after_roi_res.roi_mask, (w, h), interpolation=cv2.INTER_NEAREST),
                warp, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
            )
            if before_dep is not None:
                before_roi_res = before_roi_pre if before_roi_pre is not None else compute_depth_roi(before, before_dep, location=location)
            else:
                dep_resized = cv2.resize(after_roi_res.aligned_depth, (w, h), interpolation=cv2.INTER_NEAREST)
                dep_to_before = cv2.warpAffine(dep_resized, warp, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
                before_roi_res = DepthRoiResult(
                    location=after_roi_res.location, layer=after_roi_res.layer, depth_path=None,
                    bay_window=after_roi_res.bay_window, bay_window_norm=after_roi_res.bay_window_norm,
                    roi_bbox=after_roi_res.roi_bbox, roi_mask=after_mask_in_before, aligned_depth=dep_to_before,
                    front_mm=after_roi_res.front_mm, max_fg_mm=after_roi_res.max_fg_mm,
                    fg_pixel_ratio=float(np.count_nonzero(after_mask_in_before)) / max(1, h * w),
                    masked_rgb=prepare_soft_masked_image(before, after_mask_in_before, aligned_depth=dep_to_before, max_fg_mm=after_roi_res.max_fg_mm),
                )
            save_image(folder/'before_depth.png', before_roi_res.aligned_depth)
            save_image(folder/'after_depth.png', after_roi_res.aligned_depth)
            result['files']['before_depth'] = 'before_depth.png'
            result['files']['after_depth'] = 'after_depth.png'
            scope = ((before_roi_res.roi_mask > 0) | (after_mask_in_before > 0)).astype(np.uint8)
            if np.any(scope > 0):
                ys, xs = np.where(scope > 0)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
                roi = [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)]
                result['roi'] = roi
                depth_scope_mask = scope
                save_image(folder/'depth_roi_mask.png', scope * 255)
                result['files']['depth_roi_mask'] = 'depth_roi_mask.png'
            depth_cache_sha = before_dep_sha or after_dep_sha
            result['depth_roi'] = {
                **after_roi_res.to_summary(),
                'before_depth_native': before_dep is not None,
                'after_depth_native': after_dep is not None,
                'rgb_shape': [h, w],
                'depth_shape': list((after_dep if after_dep is not None else before_dep).shape[:2]),
            }
            log(f"照片对比启用 Depth ROI: location={location}, max_fg_mm={after_roi_res.max_fg_mm:.0f}, roi={roi}")
        if depth_scope_mask is None:
            x1,y1,x2,y2=roi_pixels(roi,before.shape)
            scope=np.zeros((h,w),np.uint8);scope[y1:y2,x1:x2]=1
        has_dual_native_depth = depth_active and (before_dep is not None) and (after_dep is not None)
        after_dep_warped = (
            cv2.warpAffine(
                cv2.resize(after_roi_res.aligned_depth, (w, h), interpolation=cv2.INTER_NEAREST),
                warp, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            )
            if has_dual_native_depth else None
        )
        changed, boxes, exposure = pixel_changes(
            before, aligned, roi, params['pixel_threshold'], params['min_change_fraction'],
            scope_mask=depth_scope_mask,
            before_depth=before_roi_res.aligned_depth if has_dual_native_depth else None,
            after_depth=after_dep_warped,
            warp=warp,
        )
        result['timings']['alignment_and_difference']=round(time.monotonic()-stage,3)
        result.update(ecc=round(ecc,4) if ecc is not None else None,
                      reference_ecc=round(reference_ecc,4) if reference_ecc is not None else None,
                      exposure_shift=round(exposure,2), warp=warp.tolist(),
                      alignment_trusted=alignment_trusted,
                      reference_alignment=reference_details,alignment=alignment_details,quality_warnings=quality_warnings,
                      comparison_reliable=not bool(quality_warnings))
        save_image(folder/'aligned.png', aligned)
        result['files']['aligned'] = 'aligned.png'
        result['image_size'] = [w, h]
        if depth_scope_mask is not None:
            result['roi_contours'] = _mask_contours_norm(depth_scope_mask, w, h)
        stage=time.monotonic();cache_key=None;old=None;cache_error=None
        try:
            log('检查上次照片参考缓存与模型指纹')
            cache_key=reference_cache.fingerprint(before_data,roi,args,depth_sha256=depth_cache_sha) if depth_cache_sha else reference_cache.fingerprint(before_data,roi,args)
            old=reference_cache.load(cache_key,(h,w))
        except (OSError,ValueError) as exc:
            cache_error=str(exc);log(f'参考缓存不可用，将重新计算：{exc}')
        result['reference_cache']={'hit':old is not None,'fingerprint':cache_key,'note':cache_error}
        result['timings']['cache_check']=round(time.monotonic()-stage,3)
        invalid=[];duplicates={'before':[],'after':[]}
        # SAM is released before MobileCLIP is loaded; a cache hit skips only the
        # selected before image. It never changes or replaces the user baseline.
        stage=time.monotonic()
        model = None
        sam_resident = False
        try:
            model, sam_resident = _acquire_resident_sam3(SAM3ConceptAdapter, args.sam3_model_dir, args.device)
            args.sam3_adapter = model
            args.location = location
            args.use_depth_roi = depth_active
            if depth_active:
                args.precomputed_depth_rois = {
                    str((folder/'before.png').resolve()): before_roi_res,
                    str((folder/'after.png').resolve()): after_roi_res,
                }
            if old is None:
                old_c, _ = collect_sam3_candidates(args, [folder/'before.png'])
                old,bad=_sam_items(old_c,'before',(h,w),scope);invalid.extend(bad)
                old,duplicates['before']=dedupe(old)
                del old_c
            new_c, _ = collect_sam3_candidates(args, [folder/'after.png'])
            new,bad=_sam_items(new_c,'after',(h,w),scope,warp);invalid.extend(bad)
            new,duplicates['after']=dedupe(new)
            del new_c
        finally:
            args.sam3_adapter = None
            args.precomputed_depth_rois = None
            _release_resident_sam3(model, sam_resident)
            if not sam_resident:
                del model
            clear_cuda()
        result['timings']['sam_and_mask_filter']=round(time.monotonic()-stage,3)
        result['candidate_counts'] = {'before':len(old),'after':len(new)}
        if not old or not new: raise Unreliable('至少一张照片在固定框中没有有效 SAM 候选，无法可靠判断')
        stage=time.monotonic()
        _candidate_assets(old,before,folder);_candidate_assets(new,aligned,folder)
        result['timings']['candidate_assets']=round(time.monotonic()-stage,3)
        stage=time.monotonic()
        engine = None
        clip_resident = False
        try:
            if isinstance(MobileCLIPClassifier, type) and hasattr(MobileCLIPClassifier, 'to_device'):
                engine = acquire_resident_mobileclip(args.mobileclip_model_dir, args.device, log)
                clip_resident = True
            else:
                engine = MobileCLIPClassifier(args.mobileclip_model_dir,args.device,log)
            need=([x for x in old if 'vector' not in x]+new)
            vectors=engine.image_vectors([x['crop'] for x in need],batch_size=batch_size)
            if len(vectors)!=len(need) or not np.isfinite(vectors).all():raise ValueError('图像特征无效')
            for item,vector in zip(need,vectors):item['vector']=vector
            result['clip_batch_sizes']=engine.last_batch_sizes
            result['timings']['mobileclip']=round(time.monotonic()-stage,3)
            if cache_key and not result['reference_cache']['hit'] and not invalid:
                stage_cache=time.monotonic()
                try:reference_cache.save(cache_key,old)
                except (OSError,ValueError) as exc:
                    result['reference_cache']['note']=f'保存缓存失败：{exc}';log(result['reference_cache']['note'])
                result['timings']['cache_save']=round(time.monotonic()-stage_cache,3)
            stage=time.monotonic()
            if has_dual_native_depth:
                for item in old + new:
                    _annotate_item_depth_stats(item, before_roi_res.aligned_depth, after_dep_warped)
            matched=match(old,new,changed,(x1,y1,x2,y2),params['similarity'],params['movement'],params['min_change_fraction'],allow_movement=alignment_trusted)
            if has_dual_native_depth and matched['changes'] and hasattr(engine, 'image_vectors'):
                if _verify_same_spot_with_clip(matched['changes'], old, new, before, aligned, folder, engine, batch_size, log):
                    matched=match(old,new,changed,(x1,y1,x2,y2),params['similarity'],params['movement'],params['min_change_fraction'],allow_movement=alignment_trusted)
            # Second-pass resolution: split/merge recovery, anti-glare depth-static pairing,
            # fragment absorption & on-demand single-side same-spot CLIP verification
            def _compute_same_spot_for_singles(side_items):
                if not side_items or not hasattr(engine, 'image_vectors'):
                    return
                synth_u = [
                    {'before_ids': [it['id']]} if side == 'before' else {'after_ids': [it['id']]}
                    for side, it in side_items
                ]
                _verify_same_spot_with_clip(
                    [], old, new, before, aligned, folder, engine, batch_size, log,
                    uncertainties=synth_u,
                    require_depth_static=False,
                )

            matched = resolve_secondary_matches(
                matched, old, new, (x1, y1, x2, y2),
                sim_threshold=0.82,
                iou_threshold=0.30,
                contain_threshold=0.55,
                same_spot_threshold=0.85,
                fragment_cover_threshold=0.50,
                glare_iou_threshold=0.65,
                glare_sim_threshold=0.65,
                has_depth=has_dual_native_depth,
                compute_same_spot=_compute_same_spot_for_singles,
            )
            sec_res = matched.get('secondary_resolution') or {}
            if any((sec_res.get('secondary_matched'), sec_res.get('same_spot_promoted'), sec_res.get('absorbed_fragments'))):
                log(
                    f"二次比对完成：晋升双侧匹配 {sec_res.get('secondary_matched', 0)} 组，"
                    f"单侧同位补齐 {sec_res.get('same_spot_promoted', 0)} 项，"
                    f"吸收 SAM 碎片 {len(sec_res.get('absorbed_fragments') or [])} 个"
                )
            # Classify before & after items using manual label-sheet MobileCLIP2 prototypes when available
            label_sheet_raw = getattr(args, 'label_sheet_xlsx', None)
            if label_sheet_raw is None:
                default_ls = ROOT / 'data' / 'labeling_sheet.xlsx'
                label_sheet_path = default_ls if default_ls.is_file() else None
            elif str(label_sheet_raw).strip():
                p_ls = Path(label_sheet_raw)
                label_sheet_path = p_ls if p_ls.is_file() else None
            else:
                label_sheet_path = None
            if label_sheet_path is not None and hasattr(engine, 'prepare_from_label_sheet'):
                try:
                    from mobileclip_classifier import summarize_category_counts, diff_category_counts
                    stage_cls = time.monotonic()
                    label_crops_dir = getattr(args, 'label_crops_dir', None)
                    if label_crops_dir is None:
                        label_crops_dir = ROOT / 'data' / 'label_crops_white'
                    cache_dir = getattr(args, 'mobileclip_cache_dir', ROOT / '.cache' / 'mobileclip2')
                    loc_boost = float(getattr(args, 'mobileclip_location_boost', 0.05))
                    low_thr = float(getattr(args, 'mobileclip_low_conf_threshold', 0.75))
                    proto_info = engine.prepare_from_label_sheet(label_sheet_path, label_crops_dir, cache_dir)
                    all_items = old + new
                    all_vecs = np.stack([x['vector'] for x in all_items], axis=0)
                    preds = engine.classify_with_label_sheet(
                        all_vecs,
                        location=location,
                        location_boost=loc_boost,
                        low_conf_threshold=low_thr,
                        top_n=3,
                    )
                    for item, pred in zip(all_items, preds):
                        item['category_name'] = pred['name']
                        item['category_score'] = pred['score']
                        item['category_visual_score'] = pred['visual_score']
                        item['category_low_confidence'] = pred['low_confidence']
                        item['category_same_location'] = pred['same_location']
                        item['category_top3'] = [
                            {'name': t['name'], 'score': t['score'], 'visual_score': t['visual_score']}
                            for t in pred['top5'][:3]
                        ]
                    # Exclude absorbed SAM fragments from counts, and mirror single-side same-spot items on the missing side
                    by_old_cls = {x['id']: x for x in old}
                    by_new_cls = {x['id']: x for x in new}
                    before_counted = [x for x in old if not x.get('absorbed_fragment')]
                    after_counted = [x for x in new if not x.get('absorbed_fragment')]
                    for m_entry in matched.get('matches', []):
                        if m_entry.get('match_stage') == 'same_spot':
                            bid, aid = m_entry.get('before_id'), m_entry.get('after_id')
                            if bid and not aid and bid in by_old_cls and not by_old_cls[bid].get('absorbed_fragment'):
                                after_counted.append(by_old_cls[bid])
                            elif aid and not bid and aid in by_new_cls and not by_new_cls[aid].get('absorbed_fragment'):
                                before_counted.append(by_new_cls[aid])
                    before_sum = summarize_category_counts(
                        before_counted, name_key='category_name', low_conf_key='category_low_confidence', score_key='category_visual_score'
                    )
                    after_sum = summarize_category_counts(
                        after_counted, name_key='category_name', low_conf_key='category_low_confidence', score_key='category_visual_score'
                    )
                    result['classification_summary'] = {
                        'prototype_info': proto_info,
                        'low_conf_threshold': low_thr,
                        'location_boost': loc_boost,
                        'absorbed_fragment_count': len((matched.get('secondary_resolution') or {}).get('absorbed_fragments') or []),
                        'same_spot_promoted_count': int((matched.get('secondary_resolution') or {}).get('same_spot_promoted', 0)),
                        'before': before_sum,
                        'after': after_sum,
                        'count_diffs': diff_category_counts(before_sum, after_sum),
                    }
                    result['timings']['label_classification'] = round(time.monotonic() - stage_cls, 3)
                except Exception as cls_exc:
                    log(f'标注库分类跳过：{cls_exc}')
        finally:
            if clip_resident:
                release_resident_mobileclip(engine)
            else:
                del engine
            clear_cuda()
        changes=matched['changes']
        by_id_cls = {item['id']: item for item in old + new}
        for c in changes:
            b_it = by_id_cls.get(c.get('before_id'))
            a_it = by_id_cls.get(c.get('after_id'))
            if b_it and b_it.get('category_name'):
                c['before_category'] = b_it['category_name']
                c['before_category_score'] = b_it.get('category_visual_score')
                c['before_low_confidence'] = bool(b_it.get('category_low_confidence', False))
            if a_it and a_it.get('category_name'):
                c['after_category'] = a_it['category_name']
                c['after_category_score'] = a_it.get('category_visual_score')
                c['after_low_confidence'] = bool(a_it.get('category_low_confidence', False))
            primary = a_it if a_it and a_it.get('category_name') else b_it
            if primary and primary.get('category_name'):
                c['category_name'] = primary['category_name']
                c['category_visual_score'] = primary.get('category_visual_score')
                c['category_low_confidence'] = bool(primary.get('category_low_confidence', False))
        result.update(matched)
        result['deduplicated']=duplicates;result['invalid_candidates']=invalid
        result['clipped_candidates']={'before':sum(x.get('clipped',False) for x in old),
                                      'after':sum(x.get('clipped',False) for x in new)}
        result['candidates']={side:[_candidate_summary(x, w, h) for x in items]
                              for side,items in [('before',old),('after',new)]}
        result['status']='changes' if changes else ('needs_review' if matched['uncertainties'] or
            matched['unsegmented_difference']['needs_review'] or invalid else 'no_observed_change')
        result['message']=('发现疑似变化（SAM 候选），请人工复核' if changes else
            '未确认物体变化；存在分割或画面差异待复核' if result['status']=='needs_review' else
            '未发现明显变化，前后可见物品已一一对应')
        if quality_warnings:
            result['computed_status']=result['status']
            result['status']='unreliable'
            result['message']='配准或参考核验未通过；已继续 SAM 和图像特征处理，结果仅供人工参考'
        result['timings']['entity_matching']=round(time.monotonic()-stage,3)
        overlay = aligned.copy()
        if depth_scope_mask is not None:
            cv2.rectangle(overlay,(x1,y1),(x2,y2),(255,255,0),2)
            contours,_=cv2.findContours((depth_scope_mask>0).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,contours,-1,(0,255,255),3)
        else:
            cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,255,255),3)
        by_id={item['id']:item for item in old+new}
        for idx,c in enumerate(changes,1):
            for key,color in [('before_id',(0,0,255)),('after_id',(0,255,0))]:
                if key in c:_mask_outline(overlay,by_id[c[key]],color,idx)
        save_image(folder/'annotation.png',overlay); result['files']['annotation']='annotation.png'
        from photo_change_visualization import render
        pair_before,pair_after,pairs=render(before,aligned,(x1,y1,x2,y2),old,new,
                                            matched['matches'],matched['uncertainties'],changes,scope_mask=depth_scope_mask)
        save_image(folder/'correspond_before.png',pair_before)
        save_image(folder/'correspond_after.png',pair_after)
        result['files'].update(correspond_before='correspond_before.png',correspond_after='correspond_after.png')
        result['correspondence_pairs']=pairs
    except Exception as exc:
        result['status'] = 'unreliable'
        result['message'] = f'无法可靠比较：{exc}' if isinstance(exc, Unreliable) else f'无法可靠比较，模型或运行错误：{type(exc).__name__}: {exc}'
        log(result['message'])
    finally:
        result['seconds'] = round(time.monotonic()-start, 2)
        if torch.cuda.is_available():
            result['peak_torch_cuda_allocated_mib'] = round(torch.cuda.max_memory_allocated()/1024/1024, 1)
        clear_cuda()
        (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
