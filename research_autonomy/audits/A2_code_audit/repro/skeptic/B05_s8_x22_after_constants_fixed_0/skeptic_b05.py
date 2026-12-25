"""Skeptic reproduction of B05 (S8, N627): X22 after.py part 4, constants fitted on the other six sets.
Written from scratch: it imports no project module (no e28_without_diode, no judge, no earlier repro).
It reads the stored errors only (errors_44runs.npz and results/x22/*.jsonl), opens no depth and runs no model.

What it computes, for MoGe-2 on whole photos (DIODE: the published cut errors, as after.py does):
  k_s   = argmin_k  mean |eU_fit + k| over the six sets other than s (photos equal in a place, places in a set, sets equal)
  score = mean over the seven sets of mean |e_c + k_s| over set s (same weights), c = U or K
  gain  = 100 * (1 - score / mean |e_c|)
Interval: 95%, places redrawn 10,000 times in every set (sets fixed), draws taken with the repo's convention
rng([20261223, index of the set in SEVEN]).multinomial(n, 1/n, 10000) so that the printed numbers can be compared.
FIXED: k_s from the data, kept in every draw (after.py part 4).   REFIT: k_s fitted again on every draw.
Also: the same two intervals with five other seed bases (Monte Carlo noise of the interval ends), and a brute-force
check of the weighted median (argmin over all candidate values) on row 0 and on 20 draws.
usage: python skeptic_b05.py"""
import glob
import hashlib
import json
import os
import re

import numpy as np

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', '..'))
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
SEED, DRAWS, CONST = 20261223, 10000, .0407


def load():
    p = f'{RA}/results/dimed_errors/errors_44runs.npz'
    assert hashlib.sha256(open(p, 'rb').read()).hexdigest().startswith('3a4c1fb53e95c176')
    z = np.load(p); E = z['E']; runs = [str(r) for r in z['runs']]; ds = z['ds'].astype(str); fn = z['fn'].astype(str); pl = z['pl'].astype(str)
    assert np.isfinite(E).all(), 'a photo with a missing error'
    assert not any(f.split('/')[0] in ('delivery_area', 'pipes', 'terrace') for f in fn[ds == 'ETH3D'])
    place = []
    for s, f, q in zip(ds, fn, pl):
        if s == 'NYUv2': place.append(str(int(re.findall(r'\d+', f)[-1]) // 8))      # blocks of 8 photo numbers
        elif s == 'DDAD': place.append(str(int(f.split('/')[1]) // 80))             # blocks of 80 frame numbers
        else: place.append(q)
    place = np.array(place)
    pub = {'U': E[:, runs.index('moge2')], 'K': E[:, runs.index('moge2_withK')]}
    rec = {}
    for path in sorted(glob.glob(f'{RA}/results/x22/*.jsonl')):
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                if r['model'] == 'moge2' and r['frame'] == 'W' and r['cam'] in 'UK':
                    key = (r['set'], r['id'], r['cam']); assert key not in rec, key; rec[key] = r['e']
    whole = {}
    for c in 'UK':
        v = np.array([pub[c][j] if s == 'DIODE' else rec[s, f, c] for j, (s, f) in enumerate(zip(ds, fn))], float)
        assert np.isfinite(v).all(); whole[c] = v
    return ds, place, {'cut': pub, 'whole': whole}


def draws(ds, place, base):
    """per set: (place index of each photo, photos per place, (DRAWS+1) x places counts; row 0 = ones)"""
    out = {}
    for i, s in enumerate(SEVEN):
        labels, j, c = np.unique(place[ds == s], return_inverse=True, return_counts=True); n = len(labels)
        cnt = np.random.default_rng([base, i]).multinomial(n, np.full(n, 1.0 / n), DRAWS)
        out[s] = (j, c, np.vstack([np.ones((1, n)), cnt.astype(float)]))
    return out


def photo_weights(ds, Dr, rows):
    """(len(rows) x photos) weights: count of the photo's place in the draw / (photos in the place * places in the set)"""
    W = np.zeros((len(rows), len(ds)))
    for s in SEVEN:
        j, c, cnt = Dr[s]; n = len(c); W[:, ds == s] = cnt[rows][:, j] / (c[j] * n)[None, :]
    return W


def run(ds, place, e_fit, e_score, base, chunk=1000):
    """gain rows (row 0 = data) for FIXED and REFIT constants, and the constants of row 0"""
    Dr = draws(ds, place, base); idx = {s: np.flatnonzero(ds == s) for s in SEVEN}
    other = {s: np.concatenate([idx[q] for q in SEVEN if q != s]) for s in SEVEN}
    order = {s: other[s][np.argsort(-e_fit[other[s]], kind='mergesort')] for s in SEVEN}          # candidates -e, ascending
    W0 = photo_weights(ds, Dr, [0])[0]; k0 = {}
    for s in SEVEN:
        cw = np.cumsum(W0[order[s]]); k0[s] = -e_fit[order[s]][int((cw < cw[-1] / 2).sum())]
    fixed = np.zeros(DRAWS + 1); refit = np.zeros(DRAWS + 1); plain = np.zeros(DRAWS + 1)
    for a in range(0, DRAWS + 1, chunk):
        rows = np.arange(a, min(a + chunk, DRAWS + 1)); W = photo_weights(ds, Dr, rows)
        for s in SEVEN:
            ws = W[:, idx[s]]; es = e_score[idx[s]]
            plain[rows] += (ws * np.abs(es)).sum(1) / 7
            fixed[rows] += (ws * np.abs(es + k0[s])).sum(1) / 7
            cw = np.cumsum(W[:, order[s]], 1); pick = (cw < cw[:, -1:] / 2).sum(1); kb = -e_fit[order[s]][pick]
            refit[rows] += (ws * np.abs(es[None, :] + kb[:, None])).sum(1) / 7
    return 100 * (1 - fixed / plain), 100 * (1 - refit / plain), k0, Dr


def brute_check(ds, e_fit, Dr, rows):
    """largest gap between the objective at the chosen k and at the brute-force argmin over all candidates"""
    idx = {s: np.flatnonzero(ds == s) for s in SEVEN}; worst = 0.0
    W = photo_weights(ds, Dr, rows)
    for s in SEVEN:
        o = np.concatenate([idx[q] for q in SEVEN if q != s]); x = -e_fit[o]
        for r in range(len(rows)):
            w = W[r, o]; cand = np.unique(x)
            # vectorised over candidates in blocks to keep memory small
            best = np.inf
            for b in range(0, len(cand), 512):
                kk = cand[b:b + 512]; best = min(best, float((w[None, :] * np.abs(x[None, :] - kk[:, None])).sum(1).min()))
            srt = np.argsort(x, kind='mergesort'); cw = np.cumsum(w[srt]); kc = x[srt][int((cw < cw[-1] / 2).sum())]
            worst = max(worst, float((w * np.abs(x - kc)).sum()) - best)
    return worst


def ends(g): return g[0], *np.percentile(g[1:], [2.5, 97.5])
def fmt(q): return f'{q[0]:.1f} [{q[1]:.1f}, {q[2]:.1f}]'


def main(argc: int, *argv: str) -> int:
    ds, place, err = load()
    print('photos per set:', {s: int((ds == s).sum()) for s in SEVEN}, 'places per set:', {s: len(np.unique(place[ds == s])) for s in SEVEN})
    print('\nA. Printed seed, 10,000 draws. gain over plain MoGe-2 whole photos (after.out.txt part 4 for FIXED)')
    keep = {}
    for fit in ('cut', 'whole'):
        for c in 'UK':
            gf, gr, k0, Dr = run(ds, place, err[fit]['U'], err['whole'][c], SEED); keep[fit, c] = (gf, gr, k0, Dr)
            print(f'  fitted on {fit} photos, camera {c}: FIXED {fmt(ends(gf))} | REFIT {fmt(ends(gr))}')
        print(f'    constants of row 0 ({fit}): ' + ', '.join(f'{s} {k:+.4f}' for s, k in k0.items()))
    gf, gr, k0, Dr = keep['whole', 'K']
    print('\n  .0407 on whole photos, camera K, same draws, for reference: ', end='')
    print(fmt(ends(run_const(ds, place, err['whole']['K'], SEED))))
    print('  share of REFIT draws with harm <= 6.7 (gain >= -6.7): %.4f%%' % (100 * np.mean(gr[1:] >= -6.7)))
    print('\nB. Brute-force argmin check of the weighted median (fit on whole U): largest objective gap, row 0 and draws 1-20:', brute_check(ds, err['whole']['U'], Dr, np.arange(21)))
    print('\nC. Monte Carlo noise of the interval ends: whole-fitted constants, camera K, five other seed bases')
    for b in range(1, 6):
        gf, gr, _, _ = run(ds, place, err['whole']['U'], err['whole']['K'], SEED + b)
        print(f'  seed base {SEED + b}: FIXED {fmt(ends(gf))} | REFIT {fmt(ends(gr))}')
    return 0


def run_const(ds, place, e, base):
    Dr = draws(ds, place, base); m = np.zeros(DRAWS + 1); p = np.zeros(DRAWS + 1)
    for a in range(0, DRAWS + 1, 1000):
        rows = np.arange(a, min(a + 1000, DRAWS + 1)); W = photo_weights(ds, Dr, rows)
        for s in SEVEN:
            k = ds == s; m[rows] += (W[:, k] * np.abs(e[k] + CONST)).sum(1) / 7; p[rows] += (W[:, k] * np.abs(e[k])).sum(1) / 7
    return 100 * (1 - m / p)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
