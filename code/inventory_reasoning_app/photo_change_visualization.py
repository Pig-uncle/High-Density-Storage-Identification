"""Draw tentative SAM correspondences without altering change decisions."""
from __future__ import annotations

import cv2

# BGR, deliberately different from the yellow ROI and neutral unmatched colors.
PALETTE = ((230, 80, 20), (180, 35, 220), (40, 175, 20), (25, 95, 235),
           (220, 190, 25), (140, 20, 140), (35, 150, 150), (210, 70, 130),
           (90, 105, 240), (180, 120, 60), (40, 200, 100), (190, 90, 240))
UNCERTAIN = (200, 200, 200)
UNMATCHED_CHANGE = (0, 140, 255)


def _outline(image, item, color, label):
    mask = (item['mask'] > 0).astype('uint8')
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, 3)
    x, y = item['box'][:2]
    pos = (int(x), max(24, int(y) - 5))
    cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, .85, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, .85, color, 2, cv2.LINE_AA)


def render(before, aligned_after, roi, old, new, matches, uncertainties, changes, scope_mask=None):
    """Use aligned-after coordinates; same numbered color is only a tentative match.

    Ambiguous/split/merged candidates are never colored as a reliable pair.
    """
    if before.shape != aligned_after.shape:
        raise ValueError('对应展示的图片尺寸不一致')
    left, right = before.copy(), aligned_after.copy()
    roi_contours = None
    if scope_mask is not None and scope_mask.shape[:2] == before.shape[:2] and (scope_mask > 0).any():
        roi_contours, _ = cv2.findContours((scope_mask > 0).astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for img in (left, right):
        cv2.rectangle(img, tuple(roi[:2]), tuple(roi[2:]), (255, 255, 0) if roi_contours else (0, 255, 255), 2 if roi_contours else 3)
        if roi_contours:
            cv2.drawContours(img, roi_contours, -1, (0, 255, 255), 3)
    by_old = {item['id']: item for item in old}
    by_new = {item['id']: item for item in new}
    uncertain = {i for u in uncertainties for k in ('before_ids', 'after_ids') for i in u.get(k, [])}
    pair_rows = []
    eligible = []
    for m in matches:
        bid, aid = m.get('before_id'), m.get('after_id')
        if m.get('match_stage') == 'same_spot':
            if (bid and bid in by_old and bid not in uncertain) or (aid and aid in by_new and aid not in uncertain):
                eligible.append(m)
        elif bid in by_old and aid in by_new and bid not in uncertain and aid not in uncertain:
            eligible.append(m)
    eligible.sort(key=lambda m: (m.get('before_id') or '', m.get('after_id') or ''))
    paired_ids = {m[k] for m in eligible for k in ('before_id', 'after_id') if m.get(k)}
    change_ids = {c[k] for c in changes for k in ('before_id', 'after_id') if k in c}
    # Draw unpaired outlines first so paired colors remain readable on top.
    for side, items, image in (('B', old, left), ('A', new, right)):
        for item in items:
            if item['id'] in paired_ids or item.get('absorbed_fragment'):
                continue
            color = UNMATCHED_CHANGE if item['id'] in change_ids else UNCERTAIN
            _outline(image, item, color, side + item['id'].split('_')[-1])
    for i, match in enumerate(eligible):
        color = PALETTE[i % len(PALETTE)]
        label = f'P{i + 1:02d}'
        bid, aid = match.get('before_id'), match.get('after_id')
        if bid and bid in by_old:
            _outline(left, by_old[bid], color, label)
            if not aid:
                _outline(right, by_old[bid], color, label)
        if aid and aid in by_new:
            _outline(right, by_new[aid], color, label)
            if not bid:
                _outline(left, by_new[aid], color, label)
        row = {'label': label, 'color': '#%02x%02x%02x' % color[::-1],
               'before_id': bid, 'after_id': aid,
               'similarity': match.get('similarity'), 'mask_iou': match.get('mask_iou'),
               'match_stage': match.get('match_stage', 'primary')}
        if match.get('same_spot_side'):
            row['same_spot_side'] = match['same_spot_side']
        pair_rows.append(row)
    return left, right, pair_rows
