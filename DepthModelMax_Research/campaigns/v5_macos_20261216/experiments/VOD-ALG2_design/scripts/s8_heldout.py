"""S8: build a layout plan (S7 choices) and evaluate the local objective on in48 (unridged, in-sample) and ho48
(held-out frames, never used for construction or selection). Every block in the chain frame (exact symmetry).
Phi = sum_{units,m,u} J_u,m / Nbar_pair(u),m, J = tr(E C E^T), E = W_u - (W_s + Delta_u). Usage: s8_heldout.py <scenario>"""
import time
import numpy as np
import torch
from common import *  # noqa: F401,F403
from s5b_sharedbasis import load_chain
from s3_loops import ridge_inplace

GROUP_FILES = {'g[1, 2, 3, 4]': 's3_L4a_r32_split_Ws.pt', 'g[1, 2, 3, 4, 5, 6]': 's3_L6_r48_split_Ws.pt',
               'g[1, 2, 3]': 's3_T3a_r32_split_Ws.pt', 'g[4, 5, 6]': 's3_T3b_r32_split_Ws.pt',
               'g[5, 6, 7, 8]': 's3_L4b_r48_split_Ws.pt'}


def lean_pair(Wa, Wb, r, Ca, Cb):
    """tying.ps_tie (2r split, PS metric, eps 1e-4) -> (W_s, Delta_a, Delta_b), fewer temporaries."""
    D = Wa - Wb
    Car, Cbr = ridge_inplace(Ca.clone()), ridge_inplace(Cb.clone())
    L = torch.linalg.cholesky(Car + Cbr)
    Y = torch.linalg.solve_triangular(L, Car, upper=False)
    Z = torch.linalg.solve_triangular(L, Cbr, upper=False)
    P = Y.T @ Z
    del Y, Z
    P = (P + P.T) / 2
    ev, Qp = torch.linalg.eigh(P)
    del P
    rt_ = ev.clamp_min(1e-15 * float(ev.max())).sqrt()
    n = min(2 * r, min(D.shape))
    if n > 0:
        U, s, Vt = torch.linalg.svd(((D @ Qp) * rt_) @ Qp.T, full_matrices=False)
        Vt = ((Vt[:n] @ Qp) / rt_) @ Qp.T
        Da = (U[:, :r] * s[:r]) @ Vt[:r]
        Db = -((U[:, r:n] * s[r:n]) @ Vt[r:n])
    else:
        Da = Db = torch.zeros_like(D)
    del Qp
    F = D - (Da - Db)
    Cd = Car - Cbr
    del Car, Cbr
    corr = torch.cholesky_solve(Cd @ F.T, L).T / 2
    return ((Wa - Da) + (Wb - Db)) / 2 + corr, Da, Db


def main(argc, *argv):
    scen = argv[1]
    plan = json.load(open(f'{OUT}/s7_layouts.json'))[scen]
    if len(argv) > 2:                                     # override group W_s files: unit=file,...
        for kv in argv[2].split(';'):
            u, f = kv.rsplit('=', 1)
            GROUP_FILES[u] = f
    t0 = time.time()
    als = load_chain()
    need = set()
    for unit in plan['choices']:
        if unit.startswith('g'):
            need |= set(json.loads(unit[1:]))
        else:
            need |= set(int(x) for x in unit.split('-'))

    def weights_for(m):                                   # chain-aligned float32 weights of matrix m only (memory)
        sd = load_sd()
        out = {}
        for k in sorted(need):
            p = bparams(sd, k)
            if k in als:
                p = T.aligned_params(p, als[k], H)
            out[k] = {m: p[m + '.weight'].to(torch.float32).clone()}
            del p
        del sd
        return out
    sp = json.load(open(SPECTRA))
    Nbar = {}
    for r in sp['items']:
        a, b = (int(x) for x in r['pair'].split('-'))
        Nbar[(a, r['matrix'])] = Nbar[(b, r['matrix'])] = r['N']
    rows = []
    for m in MATS:
        W32 = weights_for(m)
        st_in, st_ho = 'in', 'ho'                       # re-mapped per block: keeps file-backed RSS small

        def C_of(which, k):
            st = load_stats(which)
            C, _ = block_C(st, k, als.get(k), (m,))
            del st
            return C[m]
        for unit, ch in plan['choices'].items():
            ranks = ch[m]
            if unit.startswith('g'):
                g = json.loads(unit[1:])
                Ws = torch.load(f'{OUT}/{GROUP_FILES[unit]}')[m].to(torch.float64)
                for k, r in zip(g, ranks):
                    W = W32[k][m].to(torch.float64)
                    Cin = C_of(st_in, k)
                    if r == 'untie':
                        E = torch.zeros_like(W)
                    else:
                        Cr = ridge_inplace(Cin.clone())
                        e, Q = torch.linalg.eigh(Cr)
                        del Cr
                        e = e.clamp_min(0)
                        X = (((W - Ws) @ Q) * e.sqrt()) @ Q.T
                        o, i = W.shape
                        if r == 0:
                            Dl = torch.zeros_like(W)
                        elif i <= o:
                            lam, V = torch.linalg.eigh(X.T @ X)
                            Vr = V.flip(1)[:, :r]
                            Dl = ((((X @ Vr) @ Vr.T) @ Q) / e.clamp_min(1e-300).sqrt()) @ Q.T
                        else:
                            lam, Uv = torch.linalg.eigh(X @ X.T)
                            Ur = Uv.flip(1)[:, :r]
                            Dl = Ur @ (Ur.T @ (W - Ws))
                        del Q, X
                        E = W - Ws - Dl
                    Jin = jerr(E, Cin)
                    del Cin
                    Jho = jerr(E, C_of(st_ho, k))
                    rows.append(dict(unit=unit, matrix=m, block=k, rank=r, J_in=Jin, J_ho=Jho, Nbar=Nbar[(k, m)]))
            else:
                a, b = (int(x) for x in unit.split('-'))
                r = ranks[0]
                Wa, Wb = W32[a][m].to(torch.float64), W32[b][m].to(torch.float64)
                Ca, Cb = C_of(st_in, a), C_of(st_in, b)
                if r == 'untie':
                    Ea = Eb = torch.zeros_like(Wa)
                else:
                    Ws, Da, Db = lean_pair(Wa, Wb, int(r), Ca, Cb)
                    Ea, Eb = Wa - Ws - Da, Wb - Ws - Db
                    del Ws, Da, Db
                rows.append(dict(unit=unit, matrix=m, block=a, rank=r, J_in=jerr(Ea, Ca), J_ho=jerr(Ea, C_of(st_ho, a)),
                                 Nbar=Nbar[(a, m)]))
                rows.append(dict(unit=unit, matrix=m, block=b, rank=r, J_in=jerr(Eb, Cb), J_ho=jerr(Eb, C_of(st_ho, b)),
                                 Nbar=Nbar[(b, m)]))
                del Ca, Cb, Ea, Eb
            print(f'{scen} {m} {unit}: {time.time() - t0:.0f}s rss {rss_gb():.2f}', flush=True)
        del st_in, st_ho, W32
    phi_in = sum(r['J_in'] / r['Nbar'] for r in rows)
    phi_ho = sum(r['J_ho'] / r['Nbar'] for r in rows)
    by_unit = {}
    for r in rows:
        u = by_unit.setdefault(r['unit'], [0.0, 0.0])
        u[0] += r['J_in'] / r['Nbar']
        u[1] += r['J_ho'] / r['Nbar']
    res = dict(scenario=scen, phi_in=phi_in, phi_ho=phi_ho, by_unit=by_unit, rows=rows, seconds=time.time() - t0,
               max_rss_gb=rss_gb())
    print(f'{scen}: Phi_in {phi_in:.5f} Phi_ho {phi_ho:.5f}', flush=True)
    dump(f'{OUT}/s8_{scen.split(":")[0].split(" ")[0]}.json', res)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
