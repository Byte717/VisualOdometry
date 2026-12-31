"""X42: mode vs mean of the teachers' per-photo size errors (IDEAS_R1 idea 4, CPU pre-check) and same-camera focal pooling (idea 2(b) Stage 0) [E].
[E] only: every photo is an exposed benchmark photo. Description and rejection only; no teacher or estimator is selected on these numbers.
Inputs: the stored per-photo records of X37 (results/x22, results/x36), read and counted with X37's own code (imported by file path).
Counting as X37: photo error = |estimate| (e is ln(pred/truth), so a correction estimate u leaves error |u|); places equal within a set,
the six sets equal; 95% intervals from 10,000 place redraws, e28 seeds. Gain % = 100*(1 - candidate/reference), positive = candidate better.
Marks are fixed in RULES.md (written before this script was run).
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I analyze.py > analyze.out.txt 2>&1"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.dont_write_bytecode = True   # write nothing outside this folder
_spec = importlib.util.spec_from_file_location('x37_analyze', f'{ROOT}/experiments/X37_teacher_ceiling/analyze.py'); X = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(X)
D = X.D; SIX = X.SIX; T6, T5 = X.T6, X.T5; NAME = X.NAME
SETS = {'a': ('(a) 6 teachers', T6), 'b': ('(b) 5 without Depth Pro 2', T5)}
BETAS = (1, 4, 16); STEP = .001; PAD = .3; KQ = 16; CHUNK = 256


def grids(E):
    """Per photo: grid u = lo + STEP*k on [min e - PAD, max e + PAD]; returns padded (N, L) grid and validity mask."""
    lo, hi = E.min(1)-PAD, E.max(1)+PAD; n = np.floor((hi-lo)/STEP+1e-9).astype(int)+1; L = n.max(); k = np.arange(L)
    return lo[:, None]+STEP*k[None, :], k[None, :] < n[:, None]


def mode_grid(E, beta):
    """argmax over the grid of sum_t exp(-beta |u - e_t|); first maximum on ties."""
    out = np.empty(len(E))
    for s in range(0, len(E), CHUNK):
        e = E[s:s+CHUNK]; U, ok = grids(e); F = np.exp(-beta*np.abs(U[:, :, None]-e[:, None, :])).sum(2); F[~ok] = -np.inf; out[s:s+CHUNK] = U[np.arange(len(e)), F.argmax(1)]
    return out


def mode_exact(E, beta):
    """The maximiser lies on a teacher value (between neighbouring e_t the sum is a e^{bu} + b e^{-bu}, convex): best teacher point."""
    F = np.exp(-beta*np.abs(E[:, :, None]-E[:, None, :])).sum(2); return E[np.arange(len(E)), F.argmax(1)]


def objcheck(E, beta):
    """Grid vs exact mode: the summed kernel is beta*T-Lipschitz, so the grid maximum may lose at most beta*T*STEP/2; differences in location come from near-ties."""
    obj = lambda u: np.exp(-beta*np.abs(u[:, None]-E)).sum(1); g, x = mode_grid(E, beta), mode_exact(E, beta); loss = obj(x)-obj(g)
    return f'largest loss {loss.max():.5f} <= {beta*E.shape[1]*STEP/2:.5f}: {bool(loss.max() <= beta*E.shape[1]*STEP/2+1e-12)}; photos whose location differs by > .001: {100*np.mean(np.abs(g-x) > .001):.1f}%'


def softmid(E):
    """Tail centres of the log-mixture ln (1/T) sum_t exp(-|u - e_t|): right c_R = ln mean exp(e), left c_L = -ln mean exp(-e); their midpoint."""
    return (np.log(np.exp(E).mean(1))-np.log(np.exp(-E).mean(1)))/2


def compat(E, beta, inside=False):
    """IDEAS_R1 4: queries u_k (KQ points on [min e - PAD, max e + PAD]); target S_k = [(1/T) sum_t exp(-|u_k - e_t|)]^beta
    (inside=True: S_k = (1/T) sum_t exp(-beta |u_k - e_t|), sensitivity); decode u = argmin_u sum_k (ln S_k + beta |u_k - u|)^2 on the STEP grid."""
    out = np.empty(len(E))
    for s in range(0, len(E), CHUNK):
        e = E[s:s+CHUNK]; lo, hi = e.min(1)-PAD, e.max(1)+PAD; uk = lo[:, None]+(hi-lo)[:, None]*np.linspace(0, 1, KQ)[None, :]
        lnS = np.log(np.exp(-beta*np.abs(uk[:, :, None]-e[:, None, :])).mean(2)) if inside else beta*np.log(np.exp(-np.abs(uk[:, :, None]-e[:, None, :])).mean(2))
        U, ok = grids(e); J = ((lnS[:, None, :]+beta*np.abs(uk[:, None, :]-U[:, :, None]))**2).sum(2); J[~ok] = np.inf; out[s:s+CHUNK] = U[np.arange(len(e)), J.argmin(1)]
    return out


def estimators(E):
    o = {'mean': E.mean(1), 'median': np.median(E, 1)}
    for b in BETAS: o[f'mode{b}'] = mode_grid(E, b)
    for b in BETAS: o[f'modex{b}'] = mode_exact(E, b)
    for b in BETAS: o[f'compat{b}'] = compat(E, b)
    for b in BETAS: o[f'compatin{b}'] = compat(E, b, inside=True)
    return o


class Sub:
    """X37 Table counting on any list of sets (sets without photos are left out by the caller)."""
    def __init__(self, d, p, sets): self.d, self.p, self.sets, self.cols, self.at = d, p, sets, [], {}
    def add(self, name, x): x = np.asarray(x, float); assert np.isfinite(x).all(), name; self.at[name] = len(self.cols); self.cols.append(x)
    def run(self): self.M = D.means(np.stack(self.cols, 1), self.d, self.p, sets=self.sets); return self
    def val(self, a): return X.ci(D.mean(self.M, self.sets)[:, self.at[a]])
    def gain(self, a, b): m = D.mean(self.M, self.sets); return X.ci(100*(1-m[:, self.at[a]]/m[:, self.at[b]]))


def mark_a(g): return 'KILL' if g[0] < -5 and g[2] < 0 else 'MODE HELPS' if g[0] >= 3 and g[1] > 0 else 'TIE'
def mark_b(g): return 'PASS' if g[0] >= 15 and g[1] > 0 else 'KILL' if g[0] < 5 else 'NEITHER'


def selftest():
    print('== 0. SELF-TESTS (synthetic) ==')
    rng = np.random.default_rng(0); us = rng.uniform(-.5, .5, 50); E = np.repeat(us[:, None], 6, 1)
    for b in BETAS: print(f'  noiseless (all six e_t = u*, 50 draws of u*), beta {b}: max |mode - u*| {np.abs(mode_grid(E, b)-us).max():.4f}; max |compat decode - u*| {np.abs(compat(E, b)-us).max():.4f}; inside form {np.abs(compat(E, b, True)-us).max():.4f}')
    E = rng.normal(0, .1, (300, 6)); g, x = mode_grid(E, 4), mode_exact(E, 4); print(f'  random spread .1: grid mode vs best teacher point, max |diff| {np.abs(g-x).max():.4f} (RULES expected <= .0005; see amendment: near-ties)')
    print(f'  amended check: objective at the grid mode is within beta*T*STEP/2 of the exact maximum: {objcheck(E, 4)}')
    c = [compat(E, b) for b in BETAS]; print(f'  compat decode (IDEAS form) is the same for every beta: max |beta 1 - beta 4| {np.abs(c[0]-c[1]).max():.4f}, |beta 1 - beta 16| {np.abs(c[0]-c[2]).max():.4f}')
    E1 = np.array([[0., 0., 0., 0., .6, .6]]); print(f'  worked example e = (0,0,0,0,.6,.6): mean {E1.mean():.3f}, median {np.median(E1):.3f}, ' + ', '.join(f'mode{b} {mode_grid(E1, b)[0]:.3f}' for b in BETAS)
                                                     + ', ' + ', '.join(f'compat{b} {compat(E1, b)[0]:.3f}' for b in BETAS) + ', ' + ', '.join(f'compat-inside{b} {compat(E1, b, True)[0]:.3f}' for b in BETAS))
    E2 = np.array([[-.05, -.03, 0., .02, .04, .4]]); print(f'  worked example e = (-.05,-.03,0,.02,.04,.4) (one outlier): mean {E2.mean():.3f}, median {np.median(E2):.3f}, ' + ', '.join(f'mode{b} {mode_grid(E2, b)[0]:.3f}' for b in BETAS)
                                                               + ', ' + ', '.join(f'compat{b} {compat(E2, b)[0]:.3f}' for b in BETAS) + ', ' + ', '.join(f'compat-inside{b} {compat(E2, b, True)[0]:.3f}' for b in BETAS))


def main(argc: int, *argv: str) -> int:
    print(__doc__.split('\n')[0]); selftest()
    paths = {k: f'{ROOT}/results/{k}/records.jsonl.gz' for k in ('x22', 'x36')}; print('\ninputs, sha256:'); [print(f'  {k} {X.sha(v)}') for k, v in paths.items()]
    R = X.read(paths['x22']); R36 = X.read(paths['x36']); assert not set(R) & set(R36); R.update(R36)
    _, ds, block, _, lost = D.read_public(); fn = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); assert lost == 0 and len(fn) == len(ds)
    six = np.isin(ds, SIX); d0, f0, p0 = ds[six], fn[six], block[six]
    at = dict(zip(zip(d0.tolist(), f0.tolist()), p0.tolist())); assert not [k for k, r in R.items() if k[1] in SIX and r['place'] != at[k[1], k[2]]]
    raw = {(m, c): np.array([np.nan if X.value(R.get((m, s, i, 'W', c))) is None else X.value(R[m, s, i, 'W', c]) for s, i in zip(d0, f0)], float) for m in T6 for c in 'UK'}
    keep = np.all([np.isfinite(x) for x in raw.values()], 0); d, p, f = d0[keep], p0[keep], f0[keep]; e = {k: v[keep] for k, v in raw.items()}
    print(f'photos with all six teachers in U and K (W): {keep.sum()} of {len(keep)}; per set ' + ', '.join(f'{s} {int((d == s).sum())} ({len(np.unique(p[d == s]))} places)' for s in SIX))

    print('\n== A. ESTIMATORS OF THE ENSEMBLE SIZE ERROR, per photo from the teachers\' e_t; photo error = |estimate| ==')
    T = Sub(d, p, SIX); EST = {}; Fs = {}
    for k, (_, mem) in SETS.items():
        for c in 'UK':
            E = np.stack([e[m, c] for m in mem], 1); EST[k, c] = estimators(E)
            g, x = EST[k, c]['mode4'], mode_exact(E, 4); print(f'  {k} {c}: grid mode (beta 4) vs best teacher point, max |diff| {np.abs(g-x).max():.4f}; ' + '; '.join(f'beta {b}: {objcheck(E, b)}' for b in BETAS))
            print(f'      compat decode beta 1 vs 16 max |diff| {np.abs(EST[k, c]["compat1"]-EST[k, c]["compat16"]).max():.4f}; per photo |compat - mean| median {np.median(np.abs(EST[k, c]["compat1"]-EST[k, c]["mean"])):.4f}, '
                  f'|compat - tail midpoint (ln mean e^e - ln mean e^-e)/2| median {np.median(np.abs(EST[k, c]["compat1"]-softmid(E))):.4f}, |tail midpoint - mean| median {np.median(np.abs(softmid(E)-EST[k, c]["mean"])):.4f}; teacher spread (max-min) median {np.median(np.ptp(E, 1)):.3f}')
            for n, v in EST[k, c].items(): T.add(f'{n}|{k}|{c}', np.abs(v))
            Fs[k, c] = ((E > .2).sum(1) >= 4) | ((E < -.2).sum(1) >= 4); T.add(f'F|{k}|{c}', Fs[k, c].astype(float))
    T.run()
    print('  mean |error| [95%], six sets equal, places equal; gain over the equal-log mean of the same teachers and camera:')
    for k, (lab, _) in SETS.items():
        for c in 'UK':
            print(f'  {c} {lab}:')
            for n in EST[k, c]:
                x = f'{n}|{k}|{c}'; print(f'      {n:10s} {X.tv(T.val(x))}' + ('' if n == 'mean' else f'   gain over mean {D.t(T.gain(x, f"mean|{k}|{c}"))}'))
            g = T.gain(f'mode4|{k}|{c}', f'mean|{k}|{c}'); prim = ' (PRIMARY)' if (k, c) == ('a', 'U') else ' (secondary)'
            gx = T.gain(f'modex4|{k}|{c}', f'mean|{k}|{c}')
            print(f'MARK {c} {k}: mode beta 4 vs mean {D.t(g)} -> {mark_a(g)}{prim} [exact maximiser: {D.t(gx)} -> {mark_a(gx)}]; mean {X.tv(T.val(f"mean|{k}|{c}"))} mode4 {X.tv(T.val(f"mode4|{k}|{c}"))} median {X.tv(T.val(f"median|{k}|{c}"))} compat {X.tv(T.val(f"compat4|{k}|{c}"))}')
            print('      per set mean | mode4 | median | compat: ' + '; '.join(f'{s} {T.M[s][0, T.at[f"mean|{k}|{c}"]]:.3f} {T.M[s][0, T.at[f"mode4|{k}|{c}"]]:.3f} {T.M[s][0, T.at[f"median|{k}|{c}"]]:.3f} {T.M[s][0, T.at[f"compat4|{k}|{c}"]]:.3f}' for s in SIX))
            dm = EST[k, c]['mode4']-EST[k, c]['mean']; print(f'      |mode4 - mean| per photo: median {np.median(np.abs(dm)):.4f}, 90th pct {np.percentile(np.abs(dm), 90):.4f}; |compat4 - mean|: median {np.median(np.abs(EST[k, c]["compat4"]-EST[k, c]["mean"])):.4f}; |compat4 - median|: median {np.median(np.abs(EST[k, c]["compat4"]-EST[k, c]["median"])):.4f}')

    print('\n== A2. SHARED-FAILURE SUBSET F: >= 4 teachers with e_t > .2, or >= 4 with e_t < -.2 ==')
    for k, (lab, _) in SETS.items():
        for c in 'UK':
            F = Fs[k, c]; print(f'  {c} {lab}: {F.sum()} of {len(F)} photos ({100*F.mean():.1f}%, photos equal); places and sets equal {100*T.val(f"F|{k}|{c}")[0]:.1f}% [{100*T.val(f"F|{k}|{c}")[1]:.1f}, {100*T.val(f"F|{k}|{c}")[2]:.1f}]; per set ' + ', '.join(f'{s} {int(F[d == s].sum())}' for s in SIX))
            for tag, msk in (('F', F), ('not F', ~F)):
                sets = [s for s in SIX if msk[d == s].any()]; S = Sub(d[msk], p[msk], sets)
                for n in ('mean', 'median', 'mode1', 'mode4', 'modex4', 'mode16', 'compat4'): S.add(n, np.abs(EST[k, c][n][msk]))
                S.run(); g = S.gain('mode4', 'mean')
                print(f'      {tag:5s} ({len(sets)} sets: {",".join(sets)}): mean {X.tv(S.val("mean"))}, median {X.tv(S.val("median"))}, mode4 {X.tv(S.val("mode4"))}, mode16 {X.tv(S.val("mode16"))}, compat {X.tv(S.val("compat4"))}; mode4 over mean {D.t(g)}; exact mode4 over mean {D.t(S.gain("modex4", "mean"))}')
                if (k, c) in (('a', 'U'), ('a', 'K')): print(f'FSUB {c} {k} {tag}: n {msk.sum()} mean {X.tv(S.val("mean"))} mode4 {X.tv(S.val("mode4"))} gain {D.t(g)}')
            E = np.stack([e[m, c] for m in SETS[k][1]], 1)[F]; sg = np.sign(np.median(E, 1)); print(f'      on F: share of teachers on the failing side (median over photos) {np.median((np.sign(E) == sg[:, None]).mean(1)):.2f}; mean signed ensemble e on F {E.mean(1).mean():+.3f}')

    focal(R, d, p, f)
    return 0


def focal(R, d, p, f):
    print('\n== B. SAME-CAMERA FOCAL POOLING (idea 2(b) Stage 0), U only, label error |ln f_label / f_true| ==')
    print('  Feasibility: local stored per-photo, per-teacher U fov with a true camera exists only in X37\'s records (results/x22, x36: fov, fov_true, fed per photo and teacher).')
    print('  ARKitScenes / Argoverse 2 / OctoSense: no local per-photo teacher-fov records (R2 gate2_*.json hold aggregates only). Groups here = exposed benchmark scenes/blocks.')
    rec = lambda m: [R[m, s, i, 'W', 'U'] for s, i in zip(d, f)]
    phi = {m: np.array([X.lnfocal(r) for r in rec(m)]) for m in T6}
    ft = np.array([[r['fov_true'] for r in rec(m)] for m in T6]); fed = np.array([[tuple(r['fed']) for r in rec(m)] for m in T6])
    print(f'  fov_true spread between models: {np.ptp(ft, 0).max():.2e} deg; fed size identical between models: {bool((fed == fed[:1]).all())}')
    fov, hw = ft[0], [tuple(x) for x in fed[0]]
    G = {'place': [(s, q, round(v, 6), h) for s, q, v, h in zip(d, p, fov, hw)], 'camera': [(s, round(v, 6), h) for s, v, h in zip(d, fov, hw)]}
    T = Sub(d, p, SIX); out = {}
    for gname, keys in G.items():
        _, gi = np.unique(np.array([str(x) for x in keys]), return_inverse=True); size = np.bincount(gi)[gi]
        print(f'  groups "{gname}": {gi.max()+1} groups; photos in groups of >= 2: {100*(size >= 2).mean():.1f}%; group size median {np.median(np.bincount(gi)):.0f}, max {np.bincount(gi).max()}; per set groups ' + ', '.join(f'{s} {len(np.unique(gi[d == s]))}' for s in SIX))
        for k, (_, mem) in SETS.items():
            ph = np.mean([phi[m] for m in mem], 0); pool, loo = np.empty_like(ph), np.empty_like(ph)
            for g in np.unique(gi):
                j = np.where(gi == g)[0]; pool[j] = np.median(ph[j])
                for a in j: o = j[j != a]; loo[a] = np.median(ph[o]) if len(o) else ph[a]
            if gname == 'place': T.add(f'own|{k}', np.abs(ph))
            T.add(f'pool|{gname}|{k}', np.abs(pool)); T.add(f'loo|{gname}|{k}', np.abs(loo)); out[gname, k] = (ph, pool, gi)
    T.run()
    for k, (lab, _) in SETS.items():
        print(f'  {lab}: per-photo ensemble focal error {X.tv(T.val(f"own|{k}"))}' + (' (X37: .070 [.065, .076])' if k == 'a' else ''))
        for gname in G:
            for v in ('pool', 'loo'):
                x = f'{v}|{gname}|{k}'; g = T.gain(x, f'own|{k}'); tag = f' -> {mark_b(g)}' + (' (PRIMARY)' if (gname, v, k) == ('place', 'pool', 'a') else ' (no mark; sensitivity)' if (gname, v) != ('place', 'pool') else ' (secondary)')
                print(f'      groups {gname:6s} {v:4s}: {X.tv(T.val(x))}; gain over per-photo {D.t(g)}{tag}')
                if (gname, v) == ('place', 'pool'): print(f'POOL {k} place-groups self-included: own {X.tv(T.val(f"own|{k}"))} pooled {X.tv(T.val(x))} gain {D.t(g)}{tag}')
            ph, pool, gi = out[gname, k]; dev = ph-pool; big = np.bincount(gi)[gi] >= 2
            print(f'        decomposition (photos in groups >= 2): mean |group median| {np.abs(pool[big]).mean():.3f}; mean |photo - group median| {np.abs(dev[big]).mean():.3f}')
        print('      per set per-photo | pooled (place groups): ' + '; '.join(f'{s} {T.M[s][0, T.at[f"own|{k}"]]:.3f} {T.M[s][0, T.at[f"pool|place|{k}"]]:.3f}' for s in SIX))


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
