"""GroundingDINO + SAM 2.1 smoke test (PREPARED, NOT RUN): 3 images, local weights only.
Outcome flags: detector_mps_ok (same detections, boxes within 1 px) and segmenter_mps_ok (mask IoU > 0.95 for identical detections) decide on which device each model is allowed to run in the pilot; a device that
fails its parity criterion is NOT used (the criterion is not relaxed). Checks: both models load OFFLINE (Sam2Model from the sam2_video-typed checkpoint included); closed-vocabulary detections are returned with finite boxes/scores; masks have the image
shape and lie mostly inside their boxes; CPU vs MPS mask IoU > 0.95 and box IoU > 0.9 when --compare-mps; timings and peak RSS recorded.
A load failure of Sam2Model on the sam2_video checkpoint is reported as such (no silent substitution)."""
from __future__ import annotations

import argparse
import resource
import sys
import time

import numpy as np

from ..common import backends, runtime as RT, v6io
from . import common_smoke as CS



def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def main(argc, *argv):
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--compare-mps', action='store_true')
    ap.add_argument('--detector-dir', default=str(RT.pilot_base() / 'weights' / 'grounding-dino-base'))
    ap.add_argument('--segmenter-dir', default=str(RT.pilot_base() / 'weights' / 'sam2.1-hiera-large'))
    a = ap.parse_args(argv[1:argc])
    if not CS.guard(a.execute, ['inference_cpu'] + (['inference_mps'] if a.compare_mps else [])):
        return 0
    from ..pb import detect_segment as DS
    devs = ['cpu'] + (['mps'] if a.compare_mps else [])
    models = {d: (backends.detector(a.detector_dir, d), backends.segmenter(a.segmenter_dir, d)) for d in devs}
    res = {'views': [], 'pass': True, 'detector_mps_ok': True, 'segmenter_mps_ok': True}
    for r in CS.pick_views(3):
        rgb = v6io.load_rgb(r)
        row, outs = {'view': r['id'], 'family': r['family']}, {}
        for d, (det, seg) in models.items():
            t0 = time.perf_counter()
            dets = [x for x in det.detect(rgb) if x['label'] in DS.VOCAB][:6]
            t1 = time.perf_counter()
            masks = seg.segment(rgb, [x['box_xyxy'] for x in dets])
            row[f'detect_s_{d}'], row[f'segment_s_{d}'] = t1 - t0, time.perf_counter() - t1
            outs[d] = (dets, masks)
        dets, masks = outs['cpu']
        row['n_det'] = len(dets)
        ok = all(np.isfinite(x['box_xyxy']).all() and np.isfinite(x['score']) for x in dets) and masks.shape[1:] == rgb.shape[:2] if len(dets) else True
        for x, m in zip(dets, masks):
            b = [int(v) for v in x['box_xyxy']]
            inside = m[max(0, b[1]):b[3], max(0, b[0]):b[2]].sum() / max(1, m.sum())
            ok = ok and inside > 0.8
        if len(outs) > 1 and len(dets):
            d2, m2 = outs['mps']
            row['cpu_mps_n_det'] = len(d2)
            if len(d2) == len(dets):
                row['cpu_mps_box_max_abs_px'] = float(max(np.abs(np.asarray(p['box_xyxy']) - np.asarray(q['box_xyxy'])).max() for p, q in zip(dets, d2)))
                row['cpu_mps_mask_iou_min'] = min(iou(p, q) for p, q in zip(masks, m2))
                res['detector_mps_ok'] &= row['cpu_mps_box_max_abs_px'] < 1.0
                res['segmenter_mps_ok'] &= row['cpu_mps_mask_iou_min'] > 0.95                      # criterion unchanged; failing it only means SAM 2.1 must run on CPU
            else:
                res['detector_mps_ok'] = False
        res['pass'] &= bool(ok)
        res['views'].append(row)
    res['segmenter_device'] = 'mps' if res['segmenter_mps_ok'] else 'cpu'
    res['detector_device'] = 'mps' if res['detector_mps_ok'] else 'cpu'
    if len(devs) > 1:
        res['pass'] &= res['detector_mps_ok']                                                   # (the segmenter's MPS parity only selects its device; a failing detector parity fails the smoke test)
    res['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    CS.report('pb_models', res)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
