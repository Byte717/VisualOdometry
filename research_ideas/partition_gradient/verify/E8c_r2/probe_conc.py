"""E8c review round 2, exploratory (mine): how many directions carry c(W0) at decay 3e-2?

For digits10 and planted at decay 3e-2 (non-collapsed nets; own training and measurement code from rerun_indep.py):
  K-FAC (HE12 metric: traj30, delta 0.01), per net and hidden layer:
    - share of tr(S') in the top eigenvalue, and effective rank tr(S')^2 / tr(S'^2), for S_g' and S_h';
    - c restricted to the top K eigen-pairs (ordered by mu_i lam_j) and to the rest, per net (layers 1-4 mean).
  Exact empirical Fisher (no Kronecker factorisation; the metric of c_EF), for the first 2 non-collapsed seeds and
  hidden layers 2 and 3: F = (1/N) sum_i g_i g_i^T with g_i = vec(d_i h_i^T) (4096-dim). In the eigenbasis of F,
  the share of den_EF(W0) carried by the top K eigenvectors and c_EF restricted to the top K / the rest.
Writes probe_conc.jsonl (one row per net and layer) and prints a summary.

Run from this folder: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python probe_conc.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun_indep as R  # noqa: E402  (my own code)
import common as C  # noqa: E402

KS = (1, 2, 4, 16, 64, 256)
OUT = os.path.join(HERE, 'probe_conc.jsonl')


def eff_rank(S):
    e = torch.linalg.eigvalsh(S)
    return float(e.sum() ** 2 / (e * e).sum()), float(e.max() / e.sum())


def restricted(order_w, num_terms, den_terms):
    out = {}
    tn, td = num_terms[order_w], den_terms[order_w]
    tot = float(td.sum())
    for K in KS:
        out[K] = dict(share=float(td[:K].sum()) / tot, c_top=R.ratio(float(tn[:K].sum()), float(td[:K].sum())),
                      c_rest=R.ratio(float(tn[K:].sum()), float(td[K:].sum())))
    return out


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cfg = R.recipes()
    coll = {}
    for name in ('e8c_nets_a', 'e8c_nets_b'):
        for r in R.rd(name):
            if r['kind'] == 'net':
                coll[(r['task'], r['decay_id'], r['seed'])] = r['collapsed']
    f = open(OUT, 'a', buffering=1)
    summary = {}
    for t in ('digits10', 'planted'):
        d = 'wd0.03'
        eta, T, lam, _ = cfg[(t, d)]
        seeds = [s for s in range(10) if not coll[(t, d, s)]]
        for s in seeds:
            t0 = time.time()
            D = C.TASKS[t](s)
            m, W0, Sh, Sg, mh, mg = R.train(D, eta, T, s, lam)
            Ws = [L.weight.detach().double() for L in m.layers]
            bs = [L.bias.detach().double() for L in m.layers]
            W0d = [w.double() for w in W0]
            W0n = [L.weight.detach().double() for L in C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=50000 + s).layers]
            with torch.no_grad():
                out, hs, zs = R.fwd64(Ws, bs, D['Xtr'])
                if D['n_out'] == 1:
                    out = out.squeeze(-1)
                ds = R.backprop(Ws, zs, R.out_grad(out, D['ytr'], D['n_out']))
            for l in R.HID:
                row = dict(task=t, decay_id=d, seed=s, layer=l, N=len(D['Xtr']))
                Shd, Sgd = R.damp(Sh[l], 0.01), R.damp(Sg[l], 0.01)
                row['Sg_effrank'], row['Sg_top_share'] = eff_rank(Sgd)
                row['Sh_effrank'], row['Sh_top_share'] = eff_rank(Shd)
                lh, Vh = torch.linalg.eigh(Shd)
                mg_, Ug = torch.linalg.eigh(Sgd)
                w = (mg_[:, None] * lh[None, :]).flatten()
                order = torch.argsort(w, descending=True)
                MW = (Ug.T @ Ws[l] @ Vh).flatten()
                for ref, V in (('W0', W0d[l]), ('W0null', W0n[l])):
                    M = (Ug.T @ V @ Vh).flatten()
                    row[f'kfac_{ref}'] = {K: v for K, v in restricted(order, w * MW * M, w * M * M).items()}
                if l in (2, 3) and s in seeds[:2]:
                    with torch.no_grad():
                        G = (ds[l][:, :, None] * hs[l][:, None, :]).reshape(len(D['Xtr']), -1)  # N x 4096
                        F = G.T @ G / len(D['Xtr'])
                        ev, EV = torch.linalg.eigh(F)
                        o = torch.argsort(ev, descending=True)
                        row['EF_effrank'] = float(ev.clamp_min(0).sum() ** 2 / (ev.clamp_min(0) ** 2).sum())
                        pw = EV.T @ Ws[l].flatten()
                        for ref, V in (('W0', W0d[l]), ('W0null', W0n[l])):
                            pv = EV.T @ V.flatten()
                            evc = ev.clamp_min(0)
                            row[f'ef_{ref}'] = restricted(o, evc * pw * pv, evc * pv * pv)
                            # check: the full sums equal c_EF
                            bw = ((hs[l] @ Ws[l].T) * ds[l]).sum(1)
                            bv = ((hs[l] @ V.T) * ds[l]).sum(1)
                            row[f'ef_{ref}_full_check'] = [float((evc * pw * pv).sum() / (evc * pv * pv).sum()),
                                                           float((bw * bv).sum() / (bv * bv).sum())]
                        del G, F, EV
                f.write(json.dumps(row) + '\n')
                f.flush()
                summary.setdefault((t, s), []).append(row)
            print(t, s, 'done', round(time.time() - t0, 1), 's', flush=True)
    f.close()
    # ------------------------------------------------------------------ summary
    for t in ('digits10', 'planted'):
        rows = [r for (tt, s), rs in summary.items() if tt == t for r in rs]
        print(f'\n== {t} decay 3e-2: {len({r["seed"] for r in rows})} non-collapsed nets, hidden layers 1-4')
        for k in ('Sg_effrank', 'Sg_top_share', 'Sh_effrank', 'Sh_top_share'):
            v = [r[k] for r in rows]
            print(f'  {k:13s} median {np.median(v):.3f} [min {min(v):.3f}, max {max(v):.3f}]')
        print('  K-FAC, per net (layers 1-4 mean): c(W0) on the top K pairs | on the rest; share of den(W0) in the top K')
        for K in KS:
            per = {}
            for r in rows:
                per.setdefault(r['seed'], []).append(r)
            ct = [np.mean([x['kfac_W0'][K]['c_top'] for x in v]) for v in per.values()]
            cr = [np.mean([x['kfac_W0'][K]['c_rest'] for x in v]) for v in per.values()]
            crn = [np.mean([x['kfac_W0null'][K]['c_rest'] for x in v]) for v in per.values()]
            sh = [np.mean([x['kfac_W0'][K]['share'] for x in v]) for v in per.values()]
            ci = C.paired_ci(list(np.array(cr) - np.array(crn)))
            print(f'   K={K:3d}: c_top mean {np.mean(ct):+.3f} (between-net sd {np.std(ct, ddof=1):.3f}) | c_rest mean '
                  f'{np.mean(cr):+.3f} (sd {np.std(cr, ddof=1):.3f}); rest vs null rest d {ci["mean"]:+.3f} '
                  f'[{ci["lo"]:+.3f}, {ci["hi"]:+.3f}] {ci["wins"]}/{ci["n"]} | share {np.mean(sh):.3f}')
        ef = [r for r in rows if 'ef_W0' in r]
        print(f'  exact empirical Fisher metric (c_EF), {len(ef)} layers (seeds {sorted({r["seed"] for r in ef})}, '
              f'layers 2, 3): effective rank of F median {np.median([r["EF_effrank"] for r in ef]):.1f}')
        print('   full-sum check (eigenbasis vs direct c_EF), max abs diff '
              f'{max(abs(r["ef_W0_full_check"][0] - r["ef_W0_full_check"][1]) for r in ef):.2e}')
        for K in KS:
            sh = [r['ef_W0'][K]['share'] for r in ef]
            ct = [r['ef_W0'][K]['c_top'] for r in ef]
            cr = [r['ef_W0'][K]['c_rest'] for r in ef]
            crn = [r['ef_W0null'][K]['c_rest'] for r in ef]
            print(f'   K={K:3d}: share of den_EF(W0) {np.mean(sh):.3f} | c_EF(W0) top {np.mean(ct):+.3f}, rest '
                  f'{np.mean(cr):+.3f} | null rest {np.mean(crn):+.3f}  (per layer: rest '
                  f'{[round(x, 2) for x in cr]})')
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
