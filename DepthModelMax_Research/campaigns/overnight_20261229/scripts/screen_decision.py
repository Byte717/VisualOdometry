"""The registered one-seed screens of stages 21, 22 (positional encoding, attention; reference: our model) and 23 (local branch; reference: the MoGe-2 copy).

    python screen_decision.py EXPERIMENTS_FOLDER [stage21|stage22|stage23|all] > decision.json

S = mean over the two development sets of scale-aligned AbsRel, raw likewise; protocol U (camera guessed) unless a K column is named.  Rules, as fixed in PREREG before any run:
  stage 21/22 (reference = our model's three-seed means, S 0.1021, raw 0.1936): pass if (a) S <= 0.0970 and raw <= 0.1975, or (b) raw <= 0.1839 and S <= 0.1041.
  stage 23 (reference = the copy's three-seed means, own read-out, S 0.0991, raw 0.2110): pass if (a) S <= 0.0941 and raw <= 0.2152, or (b) raw <= 0.2005 and S <= 0.1011.
  camera-aware claim (stage 21): p3 or p4 has S on protocol K at least 2 % (relative) below BOTH p1 and cc, and its S on protocol U is not above theirs.
A run that is missing or not complete is reported as such, never filled in.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SETS = ('arkit_dev', 'hypersim_dev')
RULES = {'ours': {'S': 0.1021, 'raw': 0.1936, 'a': (0.0970, 0.1975), 'b': (0.1839, 0.1041)},
         'copy': {'S': 0.0991, 'raw': 0.2110, 'a': (0.0941, 0.2152), 'b': (0.2005, 0.1011)}}
STAGES = {'stage21': ('ours', ['detail12_moge5_blur_%s' % k for k in ('p3', 'cc', 'p1', 'p4', 'p2', 'p5')]),
          'stage22': ('ours', ['detail12_moge5_blur_%s' % k for k in ('a1', 'a2', 'a5')]),
          'stage23': ('copy', ['dual_b_blur', 'dual_c_blur', 'dual_d_blur'])}


def score(folder: Path, model: str, protocol: str):
    path = folder / ('%s_all_still_rooms__long' % model) / 'result.json'
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if result.get('status') != 'complete':
        return {'status': result.get('status', 'unknown')}
    s = result['splits']
    return {'S': sum(s['%s_%s' % (d, protocol)]['absrel_si'] for d in SETS) / 2, 'raw': sum(s['%s_%s' % (d, protocol)]['absrel'] for d in SETS) / 2,
            'arkit_S': s['arkit_dev_%s' % protocol]['absrel_si'], 'hypersim_S': s['hypersim_dev_%s' % protocol]['absrel_si'],
            'params': result.get('params'), 'train_seconds': result.get('train_seconds')}


def passes(ref: dict, x: dict) -> dict:
    (sa, ra), (rb, sb) = ref['a'], ref['b']
    a, b = x['S'] <= sa and x['raw'] <= ra, x['raw'] <= rb and x['S'] <= sb
    return {'rule_a': bool(a), 'rule_b': bool(b), 'pass': bool(a or b), 'S_change_pct': 100 * (x['S'] / ref['S'] - 1), 'raw_change_pct': 100 * (x['raw'] / ref['raw'] - 1)}


def main(argc: int, *argv: str) -> int:
    folder = Path(argv[1])
    which = argv[2] if argc > 2 else 'all'
    out = {}
    for stage, (refname, models) in STAGES.items():
        if which not in ('all', stage):
            continue
        ref, rows = RULES[refname], {}
        for m in models:
            u, k = score(folder, m, 'U'), score(folder, m, 'K')
            rows[m] = {'U': u, 'K': k, **({'screen': passes(ref, u)} if u and 'S' in u else {})}
        out[stage] = {'reference': refname, 'rules': ref, 'arms': rows}
        if stage == 'stage21':
            claim = {}
            have = lambda m: rows[m]['U'] and 'S' in rows[m]['U'] and rows[m]['K'] and 'S' in rows[m]['K']
            for arm in ('p3', 'p4'):
                m = 'detail12_moge5_blur_%s' % arm
                if not have(m):
                    continue
                controls = [c for c in ('p1', 'cc') if have('detail12_moge5_blur_%s' % c)]
                claim[arm] = {c: {'K_relative_gain_pct': 100 * (1 - rows[m]['K']['S'] / rows['detail12_moge5_blur_%s' % c]['K']['S']),
                                  'U_not_worse': bool(rows[m]['U']['S'] <= rows['detail12_moge5_blur_%s' % c]['U']['S'])} for c in controls}
                claim[arm]['holds'] = bool(len(controls) == 2 and all(v['K_relative_gain_pct'] >= 2 and v['U_not_worse'] for c, v in claim[arm].items() if c in controls))
            out[stage]['camera_aware_claim'] = claim
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
