"""Pilot PB driver. Stages (all resumable; see pb/stages.py): plan | focal-arms | detect | audit | measure-fuse | evaluate.

  python -B -m pilots.pb.run_pb plan
  python -B -m pilots.pb.run_pb focal-arms --foundation A.vitl            (CPU; hand-off file for common.run_dense_pass --focal-file)
  python -B -m pilots.pb.run_pb detect  [--device mps]                     (model inference; needs authorisation + preflight)
  python -B -m pilots.pb.run_pb audit                                      (CPU; reads GT; diagnostic)
  python -B -m pilots.pb.run_pb measure-fuse --foundation A.vitl --variant P-phys --regime K|U [--arm solver|cons]
  python -B -m pilots.pb.run_pb evaluate     --foundation A.vitl --variant P-phys --regime K|U [--arm solver|cons]
Every stage except `plan` needs a passing preflight (CPU stages need the `cpu_analysis` grant). Exit status is 0 only if the stage completed (or was already complete).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from ..common import runtime as RT, units
from ..launch import preflight as PF
from . import detect_segment as DS, priors as PR, stages as S

lofo_constant_baseline = None          # superseded by pb.folds.baseline_constant (kept name for older references)


def focal_arms(solver_focals, consensus_focals=None, h=S.H_ELAST):
    """Back-compat helper: absolute arms for solver/consensus focals plus relative arms. New code uses stages.focal_arms_json."""
    arms = {'__relative__': {'solver_lo': {'base': 'solver', 'delta': -h}, 'solver_hi': {'base': 'solver', 'delta': h}}}
    if consensus_focals:
        arms['cons'] = consensus_focals
        arms['__relative__'].update({'cons_lo': {'base': 'cons', 'delta': -h}, 'cons_hi': {'base': 'cons', 'delta': h}})
    return arms


def main(argc, *argv):
    sys.dont_write_bytecode = True
    base = RT.pilot_base() / 'weights'
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['plan', 'focal-arms', 'detect', 'audit', 'measure-fuse', 'evaluate'])
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    ap.add_argument('--segmenter-device', default='cpu', choices=['cpu', 'mps'], help='SAM 2.1 failed CPU/MPS mask parity (B2) -> CPU')
    ap.add_argument('--detector-dir', default=str(base / 'grounding-dino-base'))
    ap.add_argument('--segmenter-dir', default=str(base / 'sam2.1-hiera-large'))
    ap.add_argument('--foundation', default='A.vitl', choices=['A.vitl', 'foundationgeo'])
    ap.add_argument('--variant', default='P-phys', choices=['P-phys', 'P-phys+meas', 'P-emp'])
    ap.add_argument('--regime', default='K', choices=['K', 'U'])
    ap.add_argument('--arm', default='solver', choices=['solver', 'cons'])
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--balanced', type=int, default=0, help='scene-balanced audit tier: this many scene groups per family, one view each (detect / audit only)')
    ap.add_argument('--families', default='')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--retry-failed', action='store_true')
    a = ap.parse_args(argv[1:argc])
    rows = S._rows(families=a.families)
    if a.stage == 'plan':
        t = PR.load_table()
        print(json.dumps({'views': len(rows), 'families': units.family_summary(rows), 'vocabulary': DS.VOCAB, 'prompts': DS.prompts(), 'size_table_entries': {e['id']: e['status'] for e in t['entries']},
                          'prior_variants': t['prior_variants']}, indent=1))
        return 0
    action = {'detect': ['inference_mps' if a.device == 'mps' else 'inference_cpu']}.get(a.stage, ['cpu_analysis'])
    ok, rep = PF.preflight(action)
    if not ok:
        print(json.dumps(rep, indent=1))
        print('PREFLIGHT FAILED: nothing was run')
        return 2
    if a.stage == 'focal-arms':
        h = S.focal_arms_stage(a.foundation, a.smoke, a.force, a.families)
    elif a.stage == 'detect':
        h = S.detect_stage(a.detector_dir, a.segmenter_dir, a.device, a.smoke, a.force, a.families, a.retry_failed, a.balanced, a.segmenter_device)
    elif a.stage == 'audit':
        h = S.audit_stage(a.smoke, a.force, a.families, a.balanced)
    elif a.stage == 'measure-fuse':
        h = S.measure_fuse_stage(a.foundation, a.variant, a.regime, a.arm, a.smoke, a.force, a.families)
    else:
        h = S.evaluate_stage(a.foundation, a.variant, a.regime, a.arm, a.force)
    print(f"{a.stage}: {'already complete (nothing recomputed)' if h.skip else 'complete'}; outputs in {h.path}")
    if a.stage == 'audit' and a.balanced:
        dec = json.loads((h.path / 'tier1_decision.json').read_text())
        print(f"TIER-1 DECISION: {dec['decision']} (availability {dec['availability_point']}, Wilson upper {dec['availability_wilson_upper']:.3f}, categories passing {dec['n_categories_pass']} of the externally sourced ones)")
        return 0 if dec['decision'] == 'PROCEED' else 3                       # 3 = pre-registered STOP: the launcher halts here and the negative result is the deliverable
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
