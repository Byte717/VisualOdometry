"""Diagnosis of L265.6 (upper end 8.4 of 3.8 [-1.3, 8.4], gain of the trained network over MoGe-2 plus .0407).

Uses the project's own scorer (research_autonomy/code/c1_score.py, imported read-only): rows() of the stored panel files,
shift() of the stop places, compare() (10,000 place draws, rng seed 0). Step 1 reproduces verdict.json over_shift.
Step 2 repeats compare() with other rng seeds (same N = 10,000) to measure how much the upper end moves by redraw alone.
Step 3 does the same with N = 1,000 (the replicator's B) to compare with the replicator's 8.197 (sd .223 over 10 seeds).
"""
import json
import sys

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
sys.path.insert(0, RA + 'code')
import numpy as np  # noqa: E402
import c1_score as c  # noqa: E402

RUNS = [RA + 'results/r4_C1/runs/%s' % b for b in ('b0', 'b1', 'b2')]


def compare_seed(D, a, b, seed, N):
    """c1_score.compare with another rng seed and number of draws (same code otherwise)."""
    g = np.random.default_rng(seed); A = np.zeros(N); B = np.zeros(N); pa = pb = 0
    for R in D.values():
        x, y = c.sites(R, a), c.sites(R, b); i = g.integers(len(x), size=(N, len(x)))
        A += x.mean(1)[i].mean(1); B += y.mean(1)[i].mean(1); pa += x.mean(); pb += y.mean()
    return [float(100*(1-pb/pa))]+[float(v) for v in np.percentile(100*(1-B/A), [2.5, 97.5])]


def main(argc, *argv):
    out = {}
    T = c.rows([f'{d}/gate.jsonl' for d in RUNS], lambda r: r['role'] == 'stop')
    B = {s: c.rows([f'{d}/panel/{s}.jsonl' for d in RUNS], lambda r: True)[s] for s in c.SETS}
    k = c.shift(T); out['shift'] = k
    const, new = (lambda r: r['old']+k), (lambda r: r['new'])
    out['source_compare_seed0_N10000'] = c.compare(B, const, new)['gain']
    out['stored_verdict_over_shift'] = json.load(open(RA + 'results/r4_C1/verdict.json'))['over_shift']['gain']
    for N, seeds in ((10000, range(1, 21)), (1000, range(1, 41))):
        his = np.array([compare_seed(B, const, new, s, N)[2] for s in seeds]); los = np.array([compare_seed(B, const, new, s, N)[1] for s in seeds])
        out[f'hi_N{N}'] = dict(mean=float(his.mean()), sd=float(his.std(ddof=1)), min=float(his.min()), max=float(his.max()), n_seeds=len(his))
        out[f'lo_N{N}'] = dict(mean=float(los.mean()), sd=float(los.std(ddof=1)), min=float(los.min()), max=float(los.max()), n_seeds=len(los))
    # pooled very large draw: 200,000 draws, seed 99
    out['hi_lo_N200000_seed99'] = compare_seed(B, const, new, 99, 200000)
    json.dump(out, open(RA + 'audits/A1_replication/diagnose/G07_network/out_check_interval.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
