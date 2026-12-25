"""EFFICIENCY-1 (RULES.md): the frozen 4-model ensemble (MA, FG, UD, UK; e_ens = mean of members' e), camera U, at X25's fewest tokens
against the most, on whole (W) and cut (L) photos of the seven exposed sets. Counting: code/x12/e28_without_diode.py (means, gain).
usage: python eff1.py <repo root>          prints everything once; run once (X29's read-once rule)"""
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np

MEMBERS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
MA, M2 = 'metricanything_pointmap', 'moge2'
MODELS = MEMBERS + [M2]


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def setup(root):
    sys.path.insert(0, f'{root}/research_autonomy/code/x12')
    import e28_without_diode as e28
    return e28


def load(root, e28):
    """Published rows (as read_public keeps them, with file names), X25 low U and X22 W U."""
    z = np.load(f'{root}/research_autonomy/results/dimed_errors/errors_44runs.npz')
    ds, fn, pl = z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str)
    ok = np.isfinite(z['E']).all(1)
    block = np.array([str(int(re.findall(r'\d+', f)[-1])//8) if s == 'NYUv2' else str(int(f.split('/')[1])//80) if s == 'DDAD' else p for s, f, p in zip(ds, fn, pl)])
    runs = [str(r) for r in z['runs']]
    pub = {m: z['E'][ok, runs.index(m)] for m in MODELS}
    P, Pds, Pbl, _, nl = e28.read_public()                      # the shared reader: my rows must be its rows
    assert all(np.array_equal(pub[m], P[m]) for m in MODELS) and np.array_equal(ds[ok], Pds) and np.array_equal(block[ok], Pbl)
    rows = dict(ds=ds[ok], fn=fn[ok], block=block[ok])
    x25, x22 = {}, {}
    with gzip.open(f'{root}/research_autonomy/results/x25/records.jsonl.gz', 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r['level'] == 'low' and r['cam'] == 'U' and r['model'] in MODELS:
                x25[(r['frame'], r['model'], r['set'], r['id'])] = r['e']
    with gzip.open(f'{root}/research_autonomy/results/x22/records.jsonl.gz', 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r['frame'] == 'W' and r['cam'] == 'U' and r['model'] in MODELS:
                x22[(r['model'], r['set'], r['id'])] = r['e']
    return rows, pub, x25, x22, nl


def frame_arrays(frame, rows, pub, x25, x22):
    """few[m], most[m] per photo of the published rows; complete photos only."""
    few, most = {m: [] for m in MODELS}, {m: [] for m in MODELS}
    for i, (s, f) in enumerate(zip(rows['ds'], rows['fn'])):
        for m in MODELS:
            fr = 'W' if (s == 'DIODE' or frame == 'W') else 'L'      # DIODE's one frame stands for both (X25)
            few[m].append(x25.get((fr, m, s, f), np.nan))
            if frame == 'L' or s == 'DIODE':
                most[m].append(pub[m][i])                           # cut photos, and DIODE: the published errors
            else:
                most[m].append(x22.get((m, s, f), np.nan))
    few = {m: np.array(v, float) for m, v in few.items()}; most = {m: np.array(v, float) for m, v in most.items()}
    keep = np.all([np.isfinite(few[m]) & np.isfinite(most[m]) for m in MODELS], 0)
    return {m: v[keep] for m, v in few.items()}, {m: v[keep] for m, v in most.items()}, keep


def offset_members(few, most, ds, block, seed=20261225):
    """Cross-fitted per-member offsets: c_k from one half of the places (within each set), added on the other half."""
    rng = np.random.default_rng(seed); half = np.zeros(len(ds), bool)
    for s in sorted(set(ds)):
        u = sorted(set(block[ds == s])); a = set(np.array(u)[rng.permutation(len(u))[:len(u)//2]])
        half |= (ds == s) & np.isin(block, list(a))
    out = {}
    for m in MEMBERS:
        d = most[m] - few[m]; v = few[m].copy()
        v[half] += d[~half].mean(); v[~half] += d[half].mean(); out[m] = v
    return out


def ens(D):
    return np.mean([D[m] for m in MEMBERS], 0)


def ratio(e28, a, b, ds, block, sets):
    """R = A(|a|)/A(|b|) with the shared counting: (point, lower, upper)."""
    M = e28.means(np.abs(np.c_[a, b]), ds, block, sets=sets); m = e28.mean(M, sets); r = m[:, 0]/m[:, 1]
    return r[0], *np.percentile(r[1:], [2.5, 97.5])


def mark(R, Roff, G, P1, P2, neg):
    """RULES.md marks; R, Roff: {frame: (pt, lo, hi)}; G: cut-photo gain (pt, lo, hi)."""
    if not P1:
        return 'NO MARK (gate P1 fails)'
    if not neg:
        return 'NO MARK (negative control fails)'
    if not P2:
        return 'UNREADABLE AT ITS BAR (power P2 fails)'
    if any(np.log(R[f][2]) - np.log(R[f][1]) > .06 for f in R):
        return 'UNREADABLE (R wider than ±.03 in ln)'
    if any(Roff[f][1] > 1.03 for f in Roff) or G[1] <= 0:
        return 'KILL'
    if all(R[f][2] <= 1.03 for f in R) and G[1] > 0:
        return 'PASS'
    return 'NOT SHOWN'


def main(argc: int, *argv: str) -> int:
    root = argv[1] if argc > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    e28 = setup(root); SEVEN = e28.SEVEN
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=root).stdout.strip()
    print(f'EFFICIENCY-1  git HEAD {head}')
    for p in ['research_autonomy/results/dimed_errors/errors_44runs.npz', 'research_autonomy/results/x25/records.jsonl.gz', 'research_autonomy/results/x22/records.jsonl.gz',
              'research_autonomy/code/x12/e28_without_diode.py', 'research_ideas/efficiency1_ensemble_tokens/eff1.py', 'research_ideas/efficiency1_ensemble_tokens/RULES.md']:
        print(f'  sha256 {sha(os.path.join(root, p))}  {p}')
    rows, pub, x25, x22, nl = load(root, e28)
    print(f'  published rows kept {len(rows["ds"])} (read_public drops {nl})')
    R, Roff, G, out = {}, {}, None, {}
    P1 = neg = P2 = True
    for frame in ('L', 'W'):
        few, most, keep = frame_arrays(frame, rows, pub, x25, x22)
        ds, block = rows['ds'][keep], rows['block'][keep]
        lost = {s: int((~keep[rows['ds'] == s]).sum()) for s in SEVEN}
        ef, em = ens(few), ens(most)
        R[frame] = ratio(e28, ef, em, ds, block, SEVEN)
        Roff[frame] = ratio(e28, ens(offset_members(few, most, ds, block)), em, ds, block, SEVEN)
        M = e28.means(np.abs(np.c_[ef, em, most[MA], most[M2]]), ds, block, sets=SEVEN)
        g = e28.gain(M, 0, 2, SEVEN)
        print(f'\n[{frame}] photos {len(ds)} (lost per set {lost})')
        if frame == 'L':
            G = g; m = e28.mean(M, SEVEN); a_most = m[0, 1]; g12 = e28.gain(M, 1, 3, SEVEN)
            P1 = abs(a_most - .101) <= .001 and abs(g12[0] - 12.3) <= .3
            print(f'  P1 gate: most-token cut ensemble A {a_most:.4f} (R2.A .101), gain over MoGe-2 {g12[0]:.2f} (R2.A 12.3) -> {"holds" if P1 else "FAILS"}')
        n0 = ratio(e28, em, em, ds, block, SEVEN); ok_neg = abs(n0[0]-1) < 1e-12 and abs(n0[1]-1) < 1e-12 and abs(n0[2]-1) < 1e-12; neg &= ok_neg
        sd = float(np.std(ef - em)); hits = 0
        for k in range(200):                                   # noise first, then scaled so that R's point value is exactly 1.05
            p0 = em + np.random.default_rng(k).normal(0, sd, len(em))
            plant = p0 * 1.05 / ratio(e28, p0, em, ds, block, SEVEN)[0]
            hits += ratio(e28, plant, em, ds, block, SEVEN)[1] > 1.0
        P2 &= hits >= 160
        print(f'  negative control (few := most): R {n0[0]:.6f} [{n0[1]:.6f}, {n0[2]:.6f}] -> {"holds" if ok_neg else "FAILS"}')
        print(f'  power P2: 5% planted rise (noise sd {sd:.4f}) detected in {hits} of 200 -> {"holds" if hits >= 160 else "FAILS"}')
        print(f'  R = A(ens few)/A(ens most): {R[frame][0]:.4f} [{R[frame][1]:.4f}, {R[frame][2]:.4f}]')
        print(f'  R with cross-fitted offsets: {Roff[frame][0]:.4f} [{Roff[frame][1]:.4f}, {Roff[frame][2]:.4f}]')
        print(f'  G = gain of the few-token ensemble over MetricAnything at most: {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}]' + ('' if frame == 'L' else '  (description)'))
        print('  description, per set: R ' + ', '.join(f'{s} {ratio(e28, ef[ds == s], em[ds == s], ds[ds == s], block[ds == s], [s])[0]:.3f}' for s in SEVEN))
        print('  description, per set: G ' + ', '.join(f'{s} {e28.gain(M, 0, 2, [s])[0]:.2f}' for s in SEVEN))
        hyb = np.mean([most[MA], few['foundationgeo'], few['unidepth_v2'], few['unik3d']], 0)
        print(f'  description: hybrid (MA most, others few) / ens most: {ratio(e28, hyb, em, ds, block, SEVEN)[0]:.4f}; members few/most: '
              + ', '.join(f'{m} {ratio(e28, few[m], most[m], ds, block, SEVEN)[0]:.3f}' for m in MEMBERS))
        if frame == 'L':
            k = ds == 'KITTI'
            print(f'  description P3: MoGe-2, cut KITTI, mean e few - most {np.mean(few[M2][k] - most[M2][k]):+.4f} (X17: more tokens lower e by .028, so expect > 0)')
    print('\ncost (X25 A4000 table, whole list, without reading photos): ensemble few 1.90 h, most 4.34 h, MetricAnything most 1.64 h: 1.16x and 2.65x')
    print(f'\nMARK: {mark(R, Roff, G, P1, P2, neg)}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
