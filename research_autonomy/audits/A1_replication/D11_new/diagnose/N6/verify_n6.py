"""N6 diagnosis: re-run the DIFFERS rows of N6_S9_text with the replicator's own engine (s9lib), once with the
replicator's place order (NYUv2/DDAD blocks sorted as numbers) and once with X29's place order (np.unique of the
block labels as strings, as code/x29_ledger.py Ctx does). Same generator, seeds and set order in both.
Writes verify_n6.json next to this file. CPU only."""
import json
import math
import os
import sys
import time

REP = ('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
       'audits/A1_replication/D11_new/recompute/N6_S9_text')
sys.path.insert(0, REP)
import numpy as np  # noqa: E402
import s9lib  # noqa: E402
from s9lib import SETS, Engine, klass, T975_6  # noqa: E402
import run_all  # noqa: E402
from run_all import build_rows, eval_row, jw, DPH, MA, UK  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_orig_block = s9lib.block


def make_data(order):
    s9lib.block = _orig_block if order == 'numeric' else (lambda s, f, p: str(_orig_block(s, f, p)))
    d = s9lib.Data()
    s9lib.block = _orig_block
    return d


def fmt(x):
    return round(float(x), 3)


def main(argc: int, *argv: str) -> int:
    t0 = time.time()
    out = {}
    for order in ('numeric', 'x29_string'):
        d = make_data(order)
        R = build_rows(d.runs18)
        en = Engine(d)
        DB = d.draws('rules', 20261223, 10000)
        o = {'places': dict(zip(SETS, d.P.tolist()))}
        # leave-one-out KITTI and HAMMER for all 23 rows (change = word differs from the statement's word)
        for drop in ('KITTI', 'HAMMER'):
            sets = [x for x in SETS if x != drop]
            ch = []
            for r in sorted(R):
                w, cls, vals = eval_row(en, R[r], DB, sets)
                if w != R[r]['stmt']:
                    ch.append(r)
            o['changes_without_' + drop] = ch
        sets = [x for x in SETS if x != 'KITTI']
        w, cls, vals = eval_row(en, R[7], DB, sets)
        o['row7_noKITTI'] = {'word': jw(w), DPH: [fmt(v) for v in vals[DPH]], MA: [fmt(v) for v in vals[MA]],
                             'points': {m: fmt(en.comp(R[7]['comps'][m], d.draws('data', 0, 1), sets)[0]) for m in (DPH, MA)}}
        sets = [x for x in SETS if x != 'HAMMER']
        w, cls, vals = eval_row(en, R[20], DB, sets)
        o['row20_noHAMMER'] = {'word': jw(w), 'ci95': [fmt(v) for v in vals['c']]}
        # 20 further sets of draws: rows 9 and 12 (Draws column), row 7 without KITTI
        same9, same12, same7k = [], [], []
        for sd in range(1000, 1020):
            e2 = Engine(d)
            D = d.draws('rules', sd, 10000)
            w9, _, v9 = eval_row(e2, R[9], D, SETS)
            w12, _, v12 = eval_row(e2, R[12], D, SETS)
            w7, _, v7 = eval_row(e2, R[7], D, [x for x in SETS if x != 'KITTI'])
            same9.append(w9 == R[9]['stmt']); same12.append(w12 == R[12]['stmt']); same7k.append(len(w7) == 2)
        o['draws_row9_same_word_of_20'] = int(sum(same9))
        o['draws_row12_same_word_of_20'] = int(sum(same12))
        o['draws_row7_noKITTI_two_ahead_of_20'] = int(sum(same7k))
        # over sets at the data: per-set ln ratio, t interval 6 df, shown as 100(1-exp(.)); and the arithmetic reading
        D0 = d.draws('data', 0, 1)
        ov = {}
        for r in (1, 2, 3, 4, 13, 14, 17):
            c = R[r]['comps']['c']
            sa = en.S(c[1], D0, SETS)[0]; sb = en.S(c[2], D0, SETS)[0]
            dl = np.log(sa / sb); m = dl.mean(); h = T975_6 * dl.std(ddof=1) / math.sqrt(7)
            g = 100 * (1 - sa / sb); gm = g.mean(); gh = T975_6 * g.std(ddof=1) / math.sqrt(7)
            ov[r] = {'log': [fmt(100 * (1 - math.exp(m))), fmt(100 * (1 - math.exp(m + h))), fmt(100 * (1 - math.exp(m - h)))],
                     'arith': [fmt(gm), fmt(gm - gh), fmt(gm + gh)], 'd_per_set': [round(float(x), 5) for x in dl]}
        o['oversets'] = ov
        out[order] = o
        print(order, json.dumps({k: v for k, v in o.items() if k != 'oversets'}), round(time.time() - t0, 1), 's', flush=True)
    with open(os.path.join(HERE, 'verify_n6.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    for r, v in out['x29_string']['oversets'].items():
        print('over sets row', r, 'log', v['log'], 'arith', v['arith'])
    print('done', round(time.time() - t0, 1), 's')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
