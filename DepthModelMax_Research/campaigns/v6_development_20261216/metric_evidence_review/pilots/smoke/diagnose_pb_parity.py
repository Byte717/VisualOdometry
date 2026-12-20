"""Diagnostic for B2 (CPU vs MPS): where does the mask disagreement come from? Reports per detection: box difference (px), score difference, mask IoU with each device's OWN box and with IDENTICAL (CPU) boxes
fed to both segmenters, over N scene-spread views. Diagnosis only; the B2 acceptance criteria are not changed by it."""
from __future__ import annotations

import sys

import numpy as np

from ..common import backends, runtime as RT, v6io
from . import common_smoke as CS
from .smoke_pb_models import iou


def main(argc, *argv):
    sys.dont_write_bytecode = True
    if not CS.guard('--execute' in argv, ['inference_cpu', 'inference_mps']):
        return 0
    n = int(argv[argv.index('--n') + 1]) if '--n' in argv else 12
    from ..pb import detect_segment as DS
    wd = RT.pilot_base() / 'weights'
    M = {d: (backends.detector(str(wd / 'grounding-dino-base'), d), backends.segmenter(str(wd / 'sam2.1-hiera-large'), d)) for d in ('cpu', 'mps')}
    rows = []
    for r in CS.pick_views(n):
        rgb = v6io.load_rgb(r)
        dd = {d: sorted([x for x in M[d][0].detect(rgb) if x['label'] in DS.VOCAB], key=lambda x: -x['score'])[:6] for d in M}
        if len(dd['cpu']) != len(dd['mps']):
            rows.append({'view': r['id'], 'n_det_cpu': len(dd['cpu']), 'n_det_mps': len(dd['mps'])})
            continue
        boxes = [x['box_xyxy'] for x in dd['cpu']]
        own = {d: M[d][1].segment(rgb, [x['box_xyxy'] for x in dd[d]]) for d in M} if boxes else None
        same = {d: M[d][1].segment(rgb, boxes) for d in M} if boxes else None
        for i, (a, b) in enumerate(zip(dd['cpu'], dd['mps'])):
            rows.append({'view': r['id'], 'label': a['label'], 'box_max_abs_px': float(np.abs(np.asarray(a['box_xyxy']) - np.asarray(b['box_xyxy'])).max()), 'score_diff': abs(a['score'] - b['score']),
                         'mask_iou_own_boxes': iou(own['cpu'][i], own['mps'][i]), 'mask_iou_identical_boxes': iou(same['cpu'][i], same['mps'][i]), 'mask_area_px': int(same['cpu'][i].sum())})
    CS.report('pb_parity_diagnosis', {'rows': rows})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
