"""Variant of m570_count.py: fifty more batches, program constant only. Diagnose M570.6 ('above 0 in 76 of 101 runs of draws'): MetricAnything over MoGe-2 plus the constant, cut photos,
unknown camera, 191 photos of S8 without DIODE. Rebuilds the cell with the logic of
audits/A2_code_audit/repro/T00_edge_register_1.py (same data, places, multinomial weights W(seed, i, q), 10,000 draws)
and counts runs whose 2.5% end is above 0: (a) the source's seeds (stored 20261224 + 9000..9099) with the
constant of the program (.040744) and with .0407; (b) further batches of 101 seeds, to show the spread of the count.
Read-only on the repository."""
import json
import os
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, RA + '/code/x16'); sys.path.insert(0, RA + '/code/x12')
    os.chdir(RA)
    import same_photos as P
    E, ds, pl, own, _ = P.D.read_public(); z = np.load('results/dimed_errors/errors_44runs.npz'); fn = z['fn'].astype(str)
    at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(P.MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (P.SET[d], x['source']) for d in man for x in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{P.E020}{m}.jsonl'))} for m in P.PAIR}
    keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in P.PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]
    m2 = np.array([E['moge2_vitl_normal'][at[k]] for k in keys]); ma = np.array([E['metricanything_pointmap'][at[k]] for k in keys])
    S4 = P.S4; use = S4[:3]; u = {q: np.unique(p[s == q]) for q in S4}
    print(f'{len(keys)} photos; places without DIODE: ' + ', '.join(f'{q} {len(u[q])}' for q in use) + f'; program constant {P.D.CONST!r}')

    def pmeans(x):
        return {q: np.array([np.abs(x[(s == q) & (p == v)]).mean() for v in u[q]]) for q in use}

    def W(seed, i, q):
        n = len(u[q]); return np.vstack([np.ones(n), np.random.default_rng([seed, i]).multinomial(n, np.full(n, 1 / n), P.DRAWS)])

    pm_ma = pmeans(ma); idx = {q: i for i, q in enumerate(S4)}

    def run(seed, C):
        pm_ref = pmeans(m2 + C)
        num = den = 0
        for q in use:
            w = W(seed, idx[q], q); num = num + w @ pm_ma[q] / len(u[q]); den = den + w @ pm_ref[q] / len(u[q])
        g = 100 * (1 - num / den)
        return g[0], np.percentile(g[1:], 2.5), np.percentile(g[1:], 97.5)

    out = {}
    for C in (P.D.CONST,):
        src_seeds = [20261224] + [9000 + j for j in range(100)]
        r = np.array([run(sd, C) for sd in src_seeds])
        lo = r[:, 1]
        out[f'C={C:.6f}'] = dict(point_stored=float(r[0, 0]), interval_stored=[float(r[0, 1]), float(r[0, 2])],
                                  source_seeds_count_lo_gt0=int((lo > 0).sum()), lo_mean=float(lo.mean()), lo_sd=float(lo.std(ddof=1)))
        batches = []
        for b in range(11, 61):
            lob = np.array([run(100000 * b + j, C)[1] for j in range(101)]); batches.append(int((lob > 0).sum()))
        out[f'C={C:.6f}']['fifty_more_batches_of_101'] = batches
        print(f'C={C:.6f}: stored seed {r[0,0]:.1f} [{r[0,1]:.1f}, {r[0,2]:.1f}]; source seeds: {int((lo>0).sum())} of 101 '
              f'(mean lower end {lo.mean():.3f}, sd {lo.std(ddof=1):.3f}); fifty further batches of 101 (seeds 100000*b+j, b=11..60): {batches}', flush=True)
    json.dump(out, open(argv[1], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
