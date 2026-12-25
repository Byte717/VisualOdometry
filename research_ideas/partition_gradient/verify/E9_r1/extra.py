"""Review round 1 of E9: exploratory probes of confounds (added by the reviewer after the results were seen; no
pre-registered verdict can change because of them).

Parts
  records  (no training) joint near-tie replacement on the primary digits10 HE9 cell; per-seed numbers behind
           section 4.5's "near chance" sentence; NaN check of all arm rows.
  rival    tuning seeds 100-102, val only: digits10 all-bytes beta 0.05, small-q8 w20 and small w9 beyond the grid's
           lr edge (lr 0.003) and steps edge (16000), every lambda of the grid; plus one nesting check (a separate
           2000-step run equals the 2000-step evaluation of a longer run, decay on).
  comp     tuning seeds 100-102, val only: digits10 all-bytes beta 0.05, the compression arms at lambda 3e-3 and 5e-3
           (between the grid's 1e-3 and 1e-2), b in {3, 4, 8}.
  final    only if a probe beats the pre-registered pick on val: final seeds 0-9 of that probe's configuration (test),
           exploratory HE9 digits10 against it.

Reuses my reimplementation in rerun.py (Net, train_small); nothing of the builder's code is imported.
Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E9_r1/extra.py <part>
Writes verify/E9_r1/extra_<part>.jsonl and prints 'EXIT 0'.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import rerun as RR  # noqa: E402

TUNE = [100, 101, 102]
FINAL = list(range(10))


def rd(name):
    with open(os.path.join(ROOT, 'results', name + '.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


class Rec:
    def __init__(self, name):
        self.f = open(os.path.join(HERE, f'extra_{name}.jsonl'), 'a', buffering=1)

    def write(self, **row):
        row['t'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()


def fci(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def mark(ci):
    if ci['mean'] <= -0.5 and ci['hi'] < 0:
        return 'FAILS, HURTS'
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def comp_final_rows(task, beta, acct, lam, arm, b):
    return [r for r in rd('e9_comp_final') if r['kind'] == 'arm' and r['task'] == task and r['beta'] == beta and
            r['acct'] == acct and r['lam'] == lam and r['arm'] == arm and r['b'] == b]


def small_final(task, kind, w, lr, st, lam):
    rows = rd('e9_small_final_f0') + rd('e9_small_final_f1')
    return {r['seed']: r for r in rows if r['kind'] == 'final' and r['task'] == task and r['small_kind'] == kind and
            r['width'] == w and r['lr'] == lr and r['steps'] == st and r['lam'] == lam}


def part_records():
    # joint replacement on HE9 digits10 primary: comp runner-up (1e-2, seedA-q, b4) vs rival runner-up
    A = {r['seed']: r['test'] for r in comp_final_rows('digits10', 0.05, 'all', 1e-2, 'W-q', 4)}
    A2 = {r['seed']: r['test'] for r in comp_final_rows('digits10', 0.05, 'all', 1e-2, 'seedA-q', 4)}
    B = {s: r['test'] for s, r in small_final('digits10', 'small-q8', 20, 0.01, 4000, 1e-2).items()}
    B2 = {s: r['test'] for s, r in small_final('digits10', 'small-q8', 20, 0.01, 2000, 1e-2).items()}
    for la, a, lb, b in (('pick', A, 'pick', B), ('runner', A2, 'runner', B2), ('pick', A, 'runner', B2),
                         ('runner', A2, 'pick', B)):
        ci = C.paired_ci([100 * (a[s] - b[s]) for s in FINAL])
        print(f'HE9 digits10 all 0.05: comp {la} - rival {lb}: {fci(ci)} {mark(ci)}')
    print('per-seed HE9 digits10 (pick - pick, points):', [round(100 * (A[s] - B[s]), 1) for s in FINAL])
    # planted / global at 3e-2: per-seed test of the arms (all-bytes 0.05, b 8 for W-q / seedA-q)
    for task in ('planted', 'global'):
        for arm, b in (('W-q', 8), ('seedA-q', 8), ('seed-q', 8)):
            rr = sorted(comp_final_rows(task, 0.05, 'all', 3e-2, arm, b), key=lambda r: r['seed'])
            print(f'{task} 3e-2 {arm} b{b} per-seed test:', [round(r['test'], 3) for r in rr],
                  'mean', round(np.mean([r['test'] for r in rr]), 3))
        nets = sorted([r for r in rd('e9_comp_final') if r['kind'] == 'net' and r['task'] == task and r['lam'] == 3e-2],
                      key=lambda r: r['seed'])
        print(f'{task} 3e-2 dense per-seed test:', [round(r['test'], 3) for r in nets])
    # NaN check
    bad = [r for r in rd('e9_comp_final') + rd('e9_comp_tune') if r['kind'] == 'arm' and
           (not np.isfinite(r['val']) or (r.get('test') is not None and not np.isfinite(r['test'])))]
    print('arm rows with non-finite val/test:', len(bad))
    return 0


def part_rival():
    rec = Rec('rival')
    task = 'digits10'
    best = {}
    for kind, w in (('small-q8', 20), ('small', 9)):
        for lr in (0.003, 0.01):
            for lam in (0.0, 1e-3, 1e-2, 3e-2):
                vals = {st: [] for st in (2000, 4000, 8000, 16000)}
                for s in TUNE:
                    out, fin = RR.train_small(task, w, lr, lam, s, {2000, 4000, 8000, 16000}, False)
                    for st in vals:
                        vals[st].append(out[st][kind]['val'])
                for st, v in vals.items():
                    cnt = int(round(sum(v) * 359))
                    rec.write(kind='probe', task=task, small_kind=kind, width=w, lr=lr, lam=lam, steps=st, vals=v,
                              count=cnt, mean_val=float(np.mean(v)))
                    best[(kind, w, lr, lam, st)] = cnt
                print(kind, w, lr, lam, {st: int(round(sum(v) * 359)) for st, v in vals.items()}, flush=True)
    top = sorted(best.items(), key=lambda kv: -kv[1])[:8]
    print('top probes by val count (pre-registered pick: small-q8 w20 lr 0.01 4000 lam 1e-2, count 1048):')
    for k, v in top:
        print('  ', k, v)
    # nesting with decay: separate 2000-step run vs the 2000-step evaluation of an 8000-step run
    a, _ = RR.train_small(task, 20, 0.01, 1e-2, 100, {2000, 8000}, False)
    b, _ = RR.train_small(task, 20, 0.01, 1e-2, 100, {2000}, False)
    ok = a[2000] == b[2000]
    rec.write(kind='nest', task=task, width=20, lr=0.01, lam=1e-2, seed=100, nested=a[2000], separate=b[2000], match=ok)
    print('nesting check (digits10 w20 lr 0.01 lam 1e-2 seed 100, 2000 steps):', ok, a[2000], b[2000])
    return 0


def part_comp():
    rec = Rec('comp')
    task = 'digits10'
    res = {}
    for lam in (3e-3, 5e-3):
        for s in TUNE:
            net = RR.Net(task, lam, s)
            for arm in ('W-q', 'seed-q', 'seedA-q'):
                for b in (3, 4, 8):
                    o = net.arm(arm, b, 0.05, 'all', False)
                    rec.write(kind='probe', task=task, lam=lam, seed=s, arm=arm, b=b, beta=0.05, acct='all', a_T=net.a_T,
                              **o)
                    res.setdefault((lam, arm, b), []).append(o['val'])
    print('compression probes, digits10 all-bytes 0.05, val counts over tuning seeds (pre-registered pick '
          '(1e-2, W-q, b4) count 1047):')
    for k, v in sorted(res.items(), key=lambda kv: -sum(kv[1])):
        print('  ', k, int(round(sum(v) * 359)))
    return 0


def part_final(kind, w, lr, st, lam):
    rec = Rec('final')
    out = {}
    for s in FINAL:
        o, fin = RR.train_small('digits10', w, lr, lam, s, {st}, True)
        out[s] = o[st][kind]
        rec.write(kind='final_probe', task='digits10', small_kind=kind, width=w, lr=lr, steps=st, lam=lam, seed=s,
                  val=o[st][kind]['val'], test=o[st][kind]['test'], finite=fin)
    A = {r['seed']: r['test'] for r in comp_final_rows('digits10', 0.05, 'all', 1e-2, 'W-q', 4)}
    ci = C.paired_ci([100 * (A[s] - out[s]['test']) for s in FINAL])
    print(f'probe rival {kind} w{w} lr {lr} {st} st lam {lam}: mean test {np.mean([out[s]["test"] for s in FINAL]):.4f};'
          f' HE9 digits10 (comp pick - probe rival) {fci(ci)} {mark(ci)}')
    return 0


def main(argc: int, *argv: str) -> int:
    import torch
    torch.set_num_threads(1)
    part = argv[1]
    if part == 'records':
        rc = part_records()
    elif part == 'rival':
        rc = part_rival()
    elif part == 'comp':
        rc = part_comp()
    elif part == 'final':
        rc = part_final(argv[2], int(argv[3]), float(argv[4]), int(argv[5]), float(argv[6]))
    else:
        raise SystemExit(part)
    print('EXIT', rc, flush=True)
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
