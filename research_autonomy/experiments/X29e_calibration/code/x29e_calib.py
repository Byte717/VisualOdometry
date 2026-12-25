"""X29e: calibrate the place-redraw intervals (idea X29-I2). Rules: experiments/X29e_calibration/RULES.md ("R§n"). Post hoc; exposed sets only.
No model is run. Imported read-only: X29's readers, draws and counting (code/x29_ledger.py), X29d's cells (code/x29d_equiv.py), X29c's swap masks
and joint band (code/x29c_joint.py).
usage (OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B):
  code/x29e_calib.py selftest
  code/x29e_calib.py dryrun <x22 folder> <out folder outside X29e>     made-up numbers; small grids; no real value
  code/x29e_calib.py run <x22 folder>                                   the one run"""
import csv
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); XE = os.path.dirname(HERE); RA = os.path.dirname(os.path.dirname(XE)); REPO = os.path.dirname(RA)
for d in ('X29_verdict_ledger', 'X29c_joint_band', 'X29d_equivalence'): sys.path.insert(0, f'{RA}/experiments/{d}/code')
import x29_ledger as L29          # noqa: E402  (frozen 31ab891; recounted)
import x29c_joint as XC           # noqa: E402  (frozen 3d6ece6)
import x29d_equiv as XD           # noqa: E402  (frozen 91a3768; recounted)

SEVEN, SIX, SEED, DRAWS = L29.SEVEN, L29.SIX, L29.SEED, L29.DRAWS
M2, MA, OTHER, NAMED6, FOUR = L29.M2, L29.MA, L29.OTHER, L29.NAMED6, L29.FOUR; A, C, RF = L29.A, L29.C, L29.RF
RULES = f'{XE}/RULES.md'; X29CSV = f'{RA}/experiments/X29_verdict_ledger/ledger.csv'
GRID = [round(.70+.05*i, 2) for i in range(47)]; NULLS, SYN, SYN_SEED, TRUE_GAIN, TAU_CAP = 400, 400, 20261227, 10.0, .47; X29D_CSV = f'{RA}/experiments/X29d_equivalence/equiv_fixed.csv'
INWARD_TOL = .05; CPU_LIMIT = 60*60; T0 = time.process_time(); OUT = None; DRY = False
q3, cls = L29.q3, L29.cls
AL = {'L01', 'L02', 'L03', 'L04', 'L05', 'L06', 'L07', 'L08'}


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    if OUT is None: L29.PRE.append(s)
    else: OUT.write(s+'\n'); OUT.flush()


def cpu_check(where):
    if time.process_time()-T0 > CPU_LIMIT: say(f'STOPPED: the CPU limit of X29e at {where}; a program error (R§8)'); raise SystemExit(3)


def t(q, n=1): return f'{q[0]:.{n}f} [{q[1]:.{n}f}, {q[2]:.{n}f}]'
def q90(v): return (float(v[0]), float(np.percentile(v[1:], 5)), float(np.percentile(v[1:], 95)))


def mults_for(kappa, f): return {s: max(1., kappa*f[s]) for s in f}          # R§2 v2: each set's factor clamped at 1


def factors(P):
    """R§2 stage 1: f_s = sqrt(P/(P-1)) t(.975, P-1) / z(.975)."""
    return {s: float(np.sqrt(P[s]/(P[s]-1))*stats.t.ppf(.975, P[s]-1)/stats.norm.ppf(.975)) for s in P}


def refit_per_set(ctx, e, sets, seed, chunk=1000):
    """Ctx.refit (x29_ledger) with the per-set scores kept: {s: (DRAWS + 1,)}; the same operations."""
    W = ctx.w(seed); v = np.concatenate([-e[ctx.idx[s]] for s in sets]); lab = np.concatenate([np.full(len(ctx.idx[s]), q) for q, s in enumerate(sets)])
    o = np.argsort(v, kind='stable'); v, lab = v[o], lab[o]; out = {s: np.zeros(DRAWS+1) for s in sets}
    Wn = {s: W[s]/ctx.P[s] for s in sets}; inv = {s: (1/ctx.n[s])[ctx.j[s]] for s in sets}
    for a in range(0, DRAWS+1, chunk):
        Wp = np.hstack([Wn[s][a:a+chunk][:, ctx.j[s]]*inv[s] for s in sets])[:, o]
        for q, s in enumerate(sets):
            c = np.cumsum(Wp*(lab != q), 1); k = v[(c >= c[:, -1:]/2).argmax(1)]; m = lab == q; out[s][a:a+chunk] = (Wp[:, m]*np.abs(k[:, None]-v[m])).sum(1)
        cpu_check('a per-set refit')
    return out


class Cal:
    """Per-set draws of any spec and the gain draws, usual (mult 1) or widened (mult = kappa f_s per set)."""
    def __init__(self, ctx, e, cn):
        self.ctx, self.e, self.cn = ctx, e, cn; self.R = {}; self.nonpos = 0

    def per_set(self, spec, fd, sets):
        if spec[0] == 'refit':
            k = (fd, spec[1], spec[2], tuple(sets))
            if k not in self.R: self.R[k] = refit_per_set(self.ctx, self.e[fd, spec[1], spec[2]], list(sets), SEED)
            return self.R[k]
        M = self.cn.means(fd, SEED, False)[spec]; return {s: M[s] for s in sets}

    def gain(self, num, den, fd, sets, mult):
        if fd == 'change': return self.gain(num, den, 'whole', sets, mult)-self.gain(num, den, 'cut', sets, mult)
        Aps, Bps = self.per_set(num, fd, sets), self.per_set(den, fd, sets)
        wa, wb = ([X[s][0]+mult[s]*(X[s]-X[s][0]) for s in sets] for X in (Aps, Bps)); self.nonpos += sum(int((w <= 0).sum()) for w in wa+wb)   # R§5 v2
        return 100*(1-np.mean(wa, 0)/np.mean(wb, 0))


def cells():
    """R§4: X29d's 103 cells, and Table 5's last column (true camera, six sets) for the six named runs and the constant."""
    out = [c[:5] for c in XD.cells()]
    out += [(f'T5 K without DIODE/{m}', A(m, 'K'), A(M2, 'K'), 'cut', tuple(SIX)) for m in NAMED6]+[('T5 K without DIODE/const', C('K'), A(M2, 'K'), 'cut', tuple(SIX))]
    assert len({c[0] for c in out}) == len(out); return out


def swap_pass(ctx, e, blk, ds, cam, n_fam, mults, joint_mult=None, start=0):
    """Swap families (X29c's masks, i = start ... start + n_fam - 1): for each multiplier set, the share of single comparisons decided (95%), and per
    comparison; the share decided by the 90% interval; with joint_mult, the joint band's familywise error at that multiplier (X29c's band())."""
    dec = {k: 0 for k in mults}; per = {k: np.zeros(18) for k in mults}; d90 = {k: 0 for k in mults}; fam = 0
    for i in range(start, start+n_fam):
        flip = XC.swap_mask(i, blk, ds); X = []
        for m in OTHER:
            a, b = e['cut', m, cam], e['cut', M2, cam]; X += [np.abs(np.where(flip, b, a)), np.abs(np.where(flip, a, b))]
        M = ctx.setmeans(np.stack(X, 1), SEED, False)
        for key, mult in mults.items():
            S = np.mean([M[s][0]+mult[s]*(M[s]-M[s][0]) for s in SEVEN], 0); G = 100*(1-S[:, 0::2]/S[:, 1::2]).T
            lo, hi = np.percentile(G[:, 1:], 2.5, axis=1), np.percentile(G[:, 1:], 97.5, axis=1); hit = (lo > 0) | (hi < 0); dec[key] += int(hit.sum()); per[key] += hit
            l9, h9 = np.percentile(G[:, 1:], 5, axis=1), np.percentile(G[:, 1:], 95, axis=1); d90[key] += int(((l9 > 0) | (h9 < 0)).sum())
            if key == joint_mult: fam += any(cls(q) != 'not shown' for q in XC.band(G)['joint'])
        if i % 50 == 0: cpu_check(f'swap family {i} ({cam})')
    return {k: v/(18*n_fam) for k, v in dec.items()}, fam/n_fam, {k: v/n_fam for k, v in per.items()}, {k: v/(18*n_fam) for k, v in d90.items()}


def synthetic(ctx, e, ds, blk, f, kappa, n):
    """R§3: planted known coverage (true gain 10%); returns coverage usual, calibrated."""
    pm = lambda x, s: np.array([x[(ds == s) & (blk == p)].mean() for p in np.unique(blk[ds == s])])
    par = {}
    for s in SEVEN:
        b0, a0 = pm(np.abs(e['cut', M2, 'U']), s), pm(np.abs(e['cut', MA, 'U']), s); tau = float(np.std(np.log(a0/b0), ddof=1))
        par[s] = (float(b0.mean()), float(np.std(np.log(b0), ddof=1)), min(tau, TAU_CAP), tau > TAU_CAP)      # tau capped at .47 (R§3)
    say(f'  synthetic parameters (mu, sigma, tau; * = tau capped at {TAU_CAP}): '+', '.join(f'{s} {p[0]:.3f} {p[1]:.2f} {p[2]:.2f}{"*" if p[3] else ""}' for s, p in par.items()))
    W = ctx.w(SEED); cu = cc = 0
    for i in range(n):
        g = np.random.default_rng([SYN_SEED, i]); M = {}
        for s in SEVEN:
            mu, sig, tau, _ = par[s]; P = ctx.P[s]; b = mu*np.exp(sig*g.standard_normal(P)-sig**2/2); eps = g.laplace(0, 1/np.sqrt(2), P)
            a = .9*b*np.exp(tau*eps)*(1-tau**2/2); M[s] = W[s]@np.c_[a, b]/P
        for mult, key in (({s: 1. for s in SEVEN}, 'u'), (mults_for(kappa, f), 'c')):
            S = np.mean([M[s][0]+mult[s]*(M[s]-M[s][0]) for s in SEVEN], 0); gg = 100*(1-S[:, 0]/S[:, 1]); lo, hi = np.percentile(gg[1:], [2.5, 97.5]); hit = lo <= TRUE_GAIN <= hi
            if key == 'u': cu += hit
            else: cc += hit
    return cu/n, cc/n


def selftest():
    print('SELFTEST: made-up numbers only')
    f = factors({'a': 7, 'b': 157}); assert 1.33 < f['a'] < 1.36 and 1.00 < f['b'] < 1.02
    g = np.random.default_rng(4); ds = np.repeat(SEVEN, 30); blk = np.tile(np.repeat([f'p{i}' for i in range(10)], 3), 7); ctx = L29.Ctx(ds, blk)
    e = {('cut', m, c): g.normal(.02, .12, len(ds)) for m in [M2]+OTHER for c in 'UK'}; cn = L29.Counter(ctx, e); cal = Cal(ctx, e, cn)
    ps = refit_per_set(ctx, e['cut', M2, 'U'], SEVEN, SEED); r = ctx.refit(e['cut', M2, 'U'], SEVEN, SEED, False)[0]; assert np.max(np.abs(np.mean([ps[s] for s in SEVEN], 0)-r)) < 1e-12
    one = {s: 1. for s in SEVEN}; assert np.max(np.abs(cal.gain(A(MA, 'U'), A(M2, 'U'), 'cut', SEVEN, one)-cn.gain(A(MA, 'U'), A(M2, 'U'), 'cut', SEVEN))) < 1e-9
    assert np.max(np.abs(cal.gain(RF(MA, 'U'), RF(M2, 'U'), 'cut', SEVEN, one)-cn.gain(RF(MA, 'U'), RF(M2, 'U'), 'cut', SEVEN))) < 1e-9
    w = cal.gain(A(MA, 'U'), A(M2, 'U'), 'cut', SEVEN, {s: 2. for s in SEVEN}); u = cal.gain(A(MA, 'U'), A(M2, 'U'), 'cut', SEVEN, one); assert w[0] == u[0] and np.ptp(w) > np.ptp(u)
    print(' factors; per-set refit = Ctx.refit; mult 1 = the usual draws (abs and refit); widening keeps the point and widens the draws: holds')
    print('SELFTEST PASSES'); return 0


def main(argc: int, *argv: str) -> int:
    global OUT, XE, GRID, NULLS, SYN, DRY
    if argc > 1 and argv[1] == 'selftest': return selftest()
    if argc < 3 or argv[1] not in ('run', 'dryrun') or (argv[1] == 'dryrun' and argc < 4): print(__doc__); return 2
    deps = (RULES, os.path.abspath(__file__), f'{RA}/experiments/X29_verdict_ledger/code/x29_ledger.py', X29CSV, f'{RA}/experiments/X29c_joint_band/code/x29c_joint.py',
            f'{RA}/experiments/X29d_equivalence/code/x29d_equiv.py', X29D_CSV, f'{RA}/code/x12/e28_without_diode.py', f'{RA}/code/x12/e28_without_diode_2.py')
    DRY = argv[1] == 'dryrun'
    if DRY: assert os.path.commonpath([os.path.realpath(argv[3]), os.path.realpath(XE)]) != os.path.realpath(XE); XE = argv[3]; GRID, NULLS, SYN = GRID[:2], 20, 20
    else:
        bad = [p for p in deps if not L29.committed(p)]
        if bad: print(f'STOP: not committed or changed since the commit: {bad}'); return 1
    assert not any(os.path.exists(f'{XE}/{n}') for n in ('calib.out.txt', 'calib.csv')), 'outputs exist: one run only'
    e, ds, blk, fn = L29.read_cut(); e |= L29.read_whole(argv[2], ds, fn, e); ctx = L29.Ctx(ds, blk)
    if DRY: e = L29.made_up(e, ds, blk); say('DRY RUN: made-up numbers')
    OUT = open(f'{XE}/calib.out.txt', 'x'); OUT.write('\n'.join(L29.PRE)+'\n')
    say(f'X29e, {time.strftime("%Y-%m-%d %H:%M:%S %Z")}; git HEAD {L29.git("rev-parse", "HEAD")}; post hoc. PU1 caveat: calibrated intervals are lower bounds on width.')
    for p in deps: say(f'input {os.path.relpath(p, REPO)} sha256 {L29.sha(p)}')
    cn = L29.Counter(ctx, e); cal = Cal(ctx, e, cn); f = factors(ctx.P); one = {s: 1. for s in SEVEN}; CL = cells()
    say('stage 1 factors f_s: '+', '.join(f'{s} (P {ctx.P[s]}) {f[s]:.3f}' for s in SEVEN))
    # check (R§4)
    U = {c[0]: cal.gain(c[1], c[2], c[3], list(c[4]), one) for c in CL}
    ref = {}; want = {(x[5], x[6]): x[0] for x in XD.NAMED} | {(f'L03/{m}' if m != L29.DPH else 'L14/L14', 'DIODE out'): f'T5 K without DIODE/{m}' for m in NAMED6} | {('L06/L06', 'DIODE out'): 'T5 K without DIODE/const'}
    for r in csv.DictReader(open(X29CSV)):
        if not (r['point'] and '/' in r['row']): continue
        if r['axis'] == 'base': k = r['row'].split('/')[0] if r['row'].split('/')[0] == r['row'].split('/')[-1] else r['row']; ref[k] = tuple(float(r[x]) for x in ('point', 'low', 'high'))
        elif (r['row'], r['value']) in want: ref[want[r['row'], r['value']]] = tuple(float(r[x]) for x in ('point', 'low', 'high'))
    miss = [c[0] for c in CL if c[0] not in ref]; worst = max(max(abs(a-b) for a, b in zip(q3(U[c[0]]), ref[c[0]])) for c in CL if c[0] in ref)
    xd = {r['cell']: r for r in csv.DictReader(l for l in open(X29D_CSV) if not l.startswith('#'))}; w9 = 0; bad9 = []
    for c in CL:
        if c[0] in xd:
            u9 = q90(U[c[0]]); w9 = max(w9, abs(u9[1]-float(xd[c[0]]['low90'])), abs(u9[2]-float(xd[c[0]]['high90'])))
            if XD.classify(q3(U[c[0]]), u9) != xd[c[0]]['class']: bad9.append(c[0])
    ok = not miss and worst <= 1e-4 and w9 <= 1e-4 and not bad9 and sum(c[0] in xd for c in CL) == 103
    say(f'CHECK (R§4): usual intervals of {len(CL)} cells against X29 ledger.csv: largest difference {worst:.1e}; missing {miss}; 90% ends and classes against X29d (103 cells): largest difference {w9:.1e}, classes differing {bad9}: {"HOLDS" if ok else "FAILS"}')
    if not ok and not DRY: say('CHECK FAILS: stop'); return 1
    # stage 2 (R§2)
    mults = {'usual': one} | {k: mults_for(k, f) for k in GRID}
    rates, _, per, r90 = swap_pass(ctx, e, blk, ds, 'U', NULLS, mults)
    say(f'\nSTAGE 2 (R§2): single-interval error in {NULLS} swap families of F1 (U): usual {100*rates["usual"]:.2f}%; '+', '.join(f'kappa {k:.2f} {100*rates[k]:.2f}%' for k in GRID))
    ks = [k for k in GRID if rates[k] <= .05]; kappa = ks[0] if ks else None
    if kappa is None and rates[GRID[-1]] > .07: say('CALIBRATION FAILS (R§2): the error stays above 7% at kappa 3.00; no calibrated words'); kappa = GRID[-1]; failed = True
    else: kappa = kappa or GRID[-1]; failed = False
    cm = mults_for(kappa, f)
    say(f'  kappa = {kappa:.2f} (error {100*rates[kappa]:.2f}%{"; below 3%: over-wide" if rates[kappa] < .03 else ""}); calibrated factors (clamped at 1): '+', '.join(f'{s} {cm[s]:.3f}' for s in SEVEN))
    say(f'  per comparison at kappa (18 runs, F1; SE about 1.1 points): '+', '.join(f'{m} {100*x:.1f}%' for m, x in zip(OTHER, per[kappa]))+f'; above 7%: {[m for m, x in zip(OTHER, per[kappa]) if x > .07] or "none"}')
    say(f'  90% intervals at kappa: null error {100*r90[kappa]:.2f}% (target 10%); usual {100*r90["usual"]:.2f}%')
    r3, _, _, _ = swap_pass(ctx, e, blk, ds, 'K', NULLS, {'usual': one, 'cal': cm}, start=NULLS); _, fw, _, _ = swap_pass(ctx, e, blk, ds, 'U', NULLS, {'cal': cm}, joint_mult='cal', start=NULLS)
    say(f'  near-replicates on fresh families (i = {NULLS} to {2*NULLS-1}; description): F3 (K) single error usual {100*r3["usual"]:.2f}%, calibrated {100*r3["cal"]:.2f}%; F1 joint band familywise error calibrated {100*fw:.1f}% (target 5 +- 2)')
    cu, cc = synthetic(ctx, e, ds, blk, f, kappa, SYN); syn_ok = .93 <= cc <= .97
    say(f'\nCONTROL (R§3): planted known coverage, {SYN} synthetic data sets, true gain 10%: usual 95% intervals cover {100*cu:.1f}%, calibrated {100*cc:.1f}% (pass 93-97%): {"holds" if syn_ok else "FAILS"}')
    over = rates[kappa] < .03; words_ok = syn_ok and not failed and not over       # R§2 v2: below 3% = over-wide, no words
    # cells (R§4, R§5)
    rows = []; changes = []; inward = []; mvmax = (0., ''); cal.nonpos = 0
    with open(f'{XE}/calib.csv', 'x') as fcsv:
        fcsv.write(f'# X29e, post hoc; calibrated = max(1, kappa {kappa:.2f} x per-set factor); status: {"validated" if words_ok else "NOT validated"}{"; kappa search failed" if failed else ""}{"; over-wide" if over else ""}; usual = X22 draws (Table 5 printed some ends from X6 draws); PU1: under shared random structure calibrated intervals are lower bounds on width; exposed sets only\n')
        fcsv.write('cell,feeding,tag,abstract_level,usual,u_low,u_high,usual_class,c_low,c_high,cal_class,u90_low,u90_high,c90_low,c90_high,equiv_before,equiv_after,word_change\n')
        for cid, n, d, fd, sets in CL:
            Cg = cal.gain(n, d, fd, list(sets), cm); u, c = q3(U[cid]), q3(Cg); u9, c9 = q90(U[cid]), q90(Cg)
            eb = XD.classify(u, u9); ea = XD.classify(c, c9); al = cid.split('/')[0].split(' ')[0] in AL
            ch = (cls(u) != cls(c)) or (eb == 'within 5%' and ea != 'within 5%')
            mv = max(c[1]-u[1], u[2]-c[2], c9[1]-u9[1], u9[2]-c9[2]); mvmax = max(mvmax, (mv, cid))      # widening the per-set scores of a ratio: small inward moves possible (R§4)
            if mv > INWARD_TOL or (eb != 'within 5%' and ea == 'within 5%') or (cls(u) == 'not shown' and cls(c) != 'not shown'): inward.append(cid)
            if ch: changes.append((cid, al, t(u), cls(u), t(c), cls(c), eb, ea))
            fcsv.write(f'"{cid}",{fd},"{XD.TAG[fd]}",{int(al)},{u[0]:.4f},{u[1]:.4f},{u[2]:.4f},{cls(u)},{c[1]:.4f},{c[2]:.4f},{cls(c)},{u9[1]:.4f},{u9[2]:.4f},{c9[1]:.4f},{c9[2]:.4f},{eb},{ea},{int(ch)}\n')
            rows.append((cid, u, c)); cpu_check(cid)
    say(f'\nCELLS (R§4): {len(CL)}; largest inward move of an end {mvmax[0]:.3f} points ({mvmax[1] or "none"}); ends that moved inward by more than {INWARD_TOL} points or classes that strengthened (expected none): {inward or "none"}; widened per-set draws at or below 0: {cal.nonpos}')
    say(f'CELLS (R§4): {len(CL)}; calibrated classes differ from usual in {len(changes)}'+('' if words_ok else ' (CALIBRATION NOT VALIDATED: no verdict word is said to change)'))
    for cid, al, ut, uc, ct, cc_, eb, ea in changes: say(f'  {"[AL] " if al else ""}{cid}: usual {ut} {uc} -> calibrated {ct} {cc_}'+(f'; equivalence {eb} -> {ea}' if eb != ea else ''))
    gi = {c[0]: (n, d, fd, sets) for c in CL for (n, d, fd, sets) in [c[1:5]]}
    def cnt(prefix, members, mult=None):
        mult = mult or cm; out = []
        for m in members:
            k = f'{prefix}/{m}' if f'{prefix}/{m}' in gi else {('L03', L29.DPH): 'L14', ('L08', MA): 'L15', ('L08', L29.UK): 'L19', ('L08', L29.FG): 'L17', ('L13', L29.UK): 'L12'}.get((prefix, m))
            n, d, fd, sets = gi[k]; out.append((m, cls(q3(cal.gain(n, d, fd, list(sets), mult)))))
        return [m for m, c in out if c == 'ahead']
    say('\nCOUNTS calibrated (usual in brackets): '+'; '.join(f'{r} {len(cnt(r, mem))} ({len(cnt(r, mem, one))}) {cnt(r, mem)}' for r, mem in (('L01', OTHER), ('L02', OTHER), ('L03', OTHER), ('L13', OTHER), ('L08', (MA, L29.UK, L29.FG)), ('L11', FOUR))))
    say(f'\nREADING (R§5): {"calibration validated; the words above change" if words_ok else "calibration NOT validated; the table is description only"}. Which intervals the paper prints is the main lead\'s choice.')
    say(f'\nCPU {(time.process_time()-T0)/60:.1f} min; done'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
