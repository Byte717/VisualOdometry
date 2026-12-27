"""VOD-E027 guard G27a (VOD-PREREG Amendment 26 section 6): weights.json terms_u0 equal b1's (max |diff| = 0) and the
weights equal b1's except mask = the cap (1). Also checks the cap record, the rule re-derivation (headfit.weights_rule
with the recorded cap), the reference frames / samples, and (informational) the whitening statistics digest.
usage: python g27a.py <E027 exp dir> <b1 exp dir> [--cap 1]   (read-only; exit 0 iff G27a passes)
"""
import json
import math
import os
import sys
from pathlib import Path


def main(argc: int, *argv: str) -> int:
    args = list(argv[1:])
    cap = 1.0
    if '--cap' in args:
        i = args.index('--cap')
        cap = float(args[i + 1])
        del args[i:i + 2]
    new, old = Path(args[0]), Path(args[1])
    wn, wo = (json.loads((d / 'weights.json').read_text()) for d in (new, old))
    tn, to = wn.get('terms_u0') or {}, wo.get('terms_u0') or {}
    keys = sorted(set(tn) | set(to))
    dterm = {k: (abs(tn[k] - to[k]) if k in tn and k in to else math.inf) for k in keys}
    want = dict(wo['weights'], mask=min(float(wo['weights']['mask']), cap))
    checks = dict(
        terms_u0_equal=max(dterm.values(), default=math.inf) == 0.0,
        weights_equal_b1_except_mask=wn.get('weights') == want,
        mask_weight=wn.get('weights', {}).get('mask'),
        mask_weight_max_recorded=wn.get('mask_weight_max'),
        cap_recorded=wn.get('mask_weight_max') == cap,
        mode_equal=wn.get('mode') == wo.get('mode'),
        reference_frames_equal=wn.get('reference_frames') == wo.get('reference_frames'),
        reference_samples_equal=wn.get('reference_samples') == wo.get('reference_samples'),
        loss_version_equal=wn.get('loss_version') == wo.get('loss_version'))
    try:
        sys.path.insert(0, os.environ.get('VOD_REPO', '/Users/Shared/Code/Projects/VisualOdometry'))
        from research_reset.vodepth import headfit as HF
        checks['rule_rederived'] = HF.weights_rule(tn, wn.get('mode'), mask_max=wn.get('mask_weight_max')).get(
            'weights') == wn.get('weights')
    except Exception as e:  # noqa: BLE001
        checks['rule_rederived'] = f'not checked: {type(e).__name__}: {e}'
    ws = [d / 'whiten_stats.json' for d in (new, old)]
    if all(p.is_file() for p in ws):
        sn, so = (json.loads(p.read_text()) for p in ws)
        checks['stats_sha256_equal (informational)'] = sn.get('stats_sha256') == so.get('stats_sha256')
    passed = all(checks[k] is True for k in ('terms_u0_equal', 'weights_equal_b1_except_mask', 'cap_recorded',
                                             'mode_equal', 'reference_frames_equal', 'reference_samples_equal',
                                             'loss_version_equal', 'rule_rederived'))
    print(json.dumps(dict(G27a='pass' if passed else 'FAIL', checks=checks, max_abs_term_diff=dterm,
                          weights_new=wn.get('weights'), weights_b1=wo.get('weights')), indent=1))
    return 0 if passed else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
