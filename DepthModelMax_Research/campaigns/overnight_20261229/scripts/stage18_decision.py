"""Stage 18's decision (PREREG, fixed before any run of remote/geometry.py), applied to its output without changes.

    python stage18_decision.py FOLDER --ours NAME --copy-fit NAME --copy-own NAME [--seeds ,_s1,_s2] [--out FILE]

FOLDER holds summary.json and <run>/geometry_<set>_<protocol>.csv (remote/geometry.py).  A run is NAME + seed suffix +
"__long".  For each seed the copy's readout is the one (fitted reference, or its own) with the lower raw AbsRel, as in the
verdict.  Photos are paired by id, seeds averaged per photo, scenes resampled for 95 % intervals (geometry.compare).
Rules (PREREG, stage 18):
  1  reproduced  : shape energy (coarse + mid + fine) of ours minus the copy's is above zero in BOTH sets with each interval above zero
  2  fine share  : f = sum over the sets of the fine difference / sum of the shape-energy difference
     boundary    : relative excess of ours over the copy in scale-aligned AbsRel on boundary pixels minus that on smooth pixels,
                   on the sets that have true jumps (a real-room set with jumps on fewer than 5 % of its photos is left out)
     -> challenger if reproduced, f >= 0.5 and the boundary excess is at least 0.03
  3  otherwise   : transplantation (or the single best experiment, registered separately)
  4  readings    : share of the gap that survives at 20 px cells (>= 0.7: coarse); camera-given against camera-guessed gap
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from research_reset.match.remote import geometry as g  # noqa: E402

SETS = ('arkit_dev', 'hypersim_dev')
KEYS = ('e2_global', 'e2_coarse', 'e2_mid', 'e2_fine', 'e2_shape', 'absrel', 'absrel_si', 'size', 'absrel_si_boundary',
        'absrel_si_smooth', 'edge_f1', 'cells20_absrel_si')


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('folder')
    ap.add_argument('--ours', required=True)
    ap.add_argument('--copy-fit', required=True)
    ap.add_argument('--copy-own', required=True)
    ap.add_argument('--seeds', default=',_s1,_s2')
    ap.add_argument('--out', default='')
    a = ap.parse_args(argv[1:])
    folder = Path(a.folder)
    summary = json.loads((folder / 'summary.json').read_text())
    ours, copy, readouts = [], [], []
    for seed in a.seeds.split(','):
        name = lambda base: '%s%s__long' % (base, seed)
        raw = {r: sum(summary[name(r)]['%s/U' % s]['absrel'] for s in SETS) / 2 for r in (a.copy_fit, a.copy_own)}
        pick = min(raw, key=raw.get)
        ours.append(name(a.ours))
        copy.append(name(pick))
        readouts.append({'seed': seed or '_s0', 'chosen': pick, 'raw': {k: round(v, 4) for k, v in raw.items()}})
    result = {'ours': ours, 'copy': copy, 'readouts': readouts, 'compare': {}}
    for protocol in ('U', 'K'):
        for s in SETS:
            result['compare']['%s/%s' % (s, protocol)] = g.compare(folder, ours, copy, s, protocol, KEYS)
    cu = {s: result['compare']['%s/U' % s] for s in SETS}
    ck = {s: result['compare']['%s/K' % s] for s in SETS}
    rule1 = all(cu[s]['e2_shape']['difference'] > 0 and cu[s]['e2_shape']['low'] > 0 for s in SETS)
    total = sum(cu[s]['e2_shape']['difference'] for s in SETS)
    fine = sum(cu[s]['e2_fine']['difference'] for s in SETS)
    f = fine / total if total else float('nan')
    # which sets have true jumps: the share of photos with a boundary measure
    has_edges = {}
    for s in SETS:
        rows = g.read_csv(folder / ours[0] / ('geometry_%s_U.csv' % s))
        has_edges[s] = sum(r['absrel_si_boundary'] is not None for r in rows) / len(rows)
    edge_sets = [s for s in SETS if has_edges[s] >= 0.05]
    excess = {}
    for s in edge_sets:
        b, m = cu[s]['absrel_si_boundary'], cu[s]['absrel_si_smooth']
        excess[s] = {'boundary': b['mean_ours'] / b['mean_theirs'] - 1, 'smooth': m['mean_ours'] / m['mean_theirs'] - 1}
        excess[s]['difference'] = excess[s]['boundary'] - excess[s]['smooth']
    boundary_ok = bool(edge_sets) and all(e['difference'] >= 0.03 for e in excess.values())
    if not rule1:
        verdict = 'STOP: the shape gap is not reproduced in log-error energy (rule 1); no challenger; next experiment registered separately'
    elif f >= 0.5 and boundary_ok:
        verdict = 'CHALLENGER: fine detail is demonstrably missing (rule 2); build and screen the constrained-detail design (stage 19)'
    else:
        verdict = 'TRANSPLANT: the gap is mostly coarse or not edge-related (rule 3); no challenger; decoder transplantation or another registered experiment'
    survive = {s: cu[s]['cells20_absrel_si']['difference'] / cu[s]['absrel_si']['difference'] if cu[s]['absrel_si']['difference'] else None for s in SETS}
    result['decision'] = {'rule1_reproduced': rule1, 'shape_energy_gap_by_set': {s: cu[s]['e2_shape'] for s in SETS},
                          'fine_share_f': f, 'edge_sets': edge_sets, 'photos_with_jumps': has_edges, 'boundary_excess': excess,
                          'rule2_boundary_condition': boundary_ok, 'share_surviving_at_20px_cells': survive,
                          'camera_given_shape_gap': {s: ck[s]['absrel_si']['difference'] for s in SETS},
                          'camera_guessed_shape_gap': {s: cu[s]['absrel_si']['difference'] for s in SETS}, 'verdict': verdict}
    text = json.dumps(result, indent=1)
    if a.out:
        Path(a.out).write_text(text + '\n')
    print(json.dumps({'readouts': readouts, 'decision': result['decision']}, indent=1))
    for s in SETS:
        print('\n%s (camera guessed): mean over scenes, ours minus copy [95 %% interval]' % s)
        for k in KEYS:
            v = cu[s][k]
            print('  %-20s ours %.5f copy %.5f  diff %+.5f [%+.5f, %+.5f]' % (k, v['mean_ours'], v['mean_theirs'], v['difference'], v['low'], v['high'])
                  if v else '  %-20s no photo has it' % k)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
