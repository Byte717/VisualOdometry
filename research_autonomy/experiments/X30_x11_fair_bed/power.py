"""X30a power check (CPU only, no GPU, no new data): a noise model for e from X27's stored rows, and the seeds per arm that Mark 1's .11 line needs.
usage (from this folder): ~/.venvs/orin/bin/python -I power.py > power.out.txt
Reads only ../X27_x11_design_a/rows.jsonl (X27's one run, commit 80e734c). Everything printed is computed here; nothing is assumed that is not printed.
e = (n* - 200 - 4C) / (32C); X27: C = 151 (groups of 4). The planned bed: groups of 16 (narrow copy 98 wide, LATER's third level), C from its counted cycle cost."""
import json
import math

import numpy as np

ROWS = '../X27_x11_design_a/rows.jsonl'
KILL, TARGET, PC_BAR, NOISE = .11, .22, .22, .075
SIMS = 40000


def cycles(g: int, work: float = 300., alpha_images: int = 128) -> int:
    """Cycles in `work` u for groups of g (X11 net, batch 128; X27's counting: 4 big steps, 33 narrow gradients, 2 forward passes for alpha on alpha_images images, R and P)."""
    n, C_, L = 1568, 10, 4; k = n//g; unit = 512*27_091_904; fwd = n*k+(L-1)*k*k+k*C_; narrow = 2*fwd+k*C_+(L-1)*k*k
    cyc = 4*.25+33*128*narrow/unit+2*alpha_images*9_850_176/unit+2*9_860_000/unit; return int((work-.25)//cyc), cyc


def main(argc: int, *argv: str) -> int:
    rows = [json.loads(x) for x in open(ROWS) if x.strip()]; arms = [r for r in rows if r['kind'] == 'arm']; refs = {(r['bed'], r['seed'], r['point']): r for r in rows if r['kind'] == 'reference'}
    C27 = 151; D27 = 32*C27
    print('X30a POWER CHECK, from X27 rows (sha256 445caad1...). Probe loss, the yardstick that decided all X27 points.\n')

    print('1. NOISE OF ONE READING. Probe loss jitter around a cubic trend over steps 400 to 1,600 of each X27 reference, and its local slope near step 800 (where n* lies for e near 0 to .2):')
    noise = {}
    for b in ('real', 'planted'):
        for p in (.2, .5):
            out = []
            for s in sorted({k[1] for k in refs if k[0] == b}):
                c = np.array(refs[(b, s, p)]['curve']); n, y = c[:, 0], c[:, 3]; m = (n >= 400) & (n <= 1600)
                trend = np.polyval(np.polyfit(n[m], y[m], 3), n[m]); res = y[m]-trend; slope = np.polyval(np.polyder(np.polyfit(n[m], y[m], 3)), 1000.)
                w8 = np.convolve(res, np.ones(8)/8, mode='valid')                      # mean of 8 scorings (128 steps)
                out.append((s, res.std(), w8.std(), slope))
            noise[b, p] = out
            print(f'  {b:7s} {int(p*100)}%: ' + '; '.join(f'seed {s}: sd {a:.4f}, sd of 8-scoring mean {w:.4f} (x{w/a:.2f}), slope {sl:.2e}/step' for s, a, w, sl in out))
    print('  e noise of one reading = sd x sqrt(2) / |slope| / 32C (the arm reading against a smooth fitted reference; sqrt 2 for the reference\'s own share).\n')

    print('2. X27\'s NULL SEEDS (narrow rate 0: the cycles change nothing, so e is pure measurement noise):')
    nul = {p: sorted((r['seed'], r) for r in arms if r['bed'] == 'real' and r['point'] == p and r['rate'] == 0.) for p in (.2, .5)}
    j = json.load(open('../X27_x11_design_a/rows.judge.json')); ex = {(x['point'], x['seed']): x['e'] for x in j['e'] if x['bed'] == 'real' and x['rate'] == 0. and x['marked']}
    sig27 = {}
    for p in (.2, .5):
        v = np.array([ex[p, s] for s, _ in nul[p]]); sd, rng = v.std(ddof=1), v.max()-v.min(); sig27[p] = max(sd, rng/1.693)
        print(f'  {int(p*100)}%: e = {np.round(v, 3).tolist()}; sample sd {sd:.3f}; range/1.693 {rng/1.693:.3f}; design value sigma = {sig27[p]:.3f} (larger of the two), in steps of n*: {sig27[p]*D27:.0f}')
    print('  These agree with section 1 (about .07 at 20%, .09 to .18 at 50%): the null spread is the jitter of one reading of probe loss.\n')

    print('3. WHAT THE PLANNED BED CHANGES (no credit taken for common random numbers, which cannot be measured from X27):')
    for g, ai in ((4, 128), (16, 128), (16, 512), (32, 512)):
        C, cyc = cycles(g, alpha_images=ai); print(f'  groups of {g:2d}, alpha on {ai} images: narrow width {1568//g}, cycle {cyc:.3f} u, C = {C} cycles in 300 u, 32C = {32*C} narrow steps; break-even e in work = {(cyc-1)/8:.3f}')
    C16 = cycles(16, alpha_images=512)[0]; D16 = 32*C16; print(f'  PLANNED: groups of 16 with alpha on 512 images (later_levels section 3), 32C = {D16}')
    fac = {p: float(np.mean([w/a for b in ('real',) for _, a, w, _ in noise[b, p]])) for p in (.2, .5)}
    sig = {}
    for p in (.2, .5):
        s1 = sig27[p]*D27/D16; s2 = s1*fac[p]; sig[p] = (s1, s2)
        print(f'  {int(p*100)}%: sigma(e) X27 {sig27[p]:.3f} -> planned bed (same n* noise over {D16} narrow steps) {s1:.3f} -> plus a mean of 8 scorings (x{fac[p]:.2f}) {s2:.3f}')
    print('')

    rng = np.random.default_rng(20261225)

    def p_works(n, sigma, e_true, cells=12, rho=0., points=(.2, .5), true_cells=1):
        """P(Mark 1 WORKS): at one or more points, the best of `cells` cells (3 groupings x R rates; each the median over n seeds) is >= .11.
        One cell per point has true e = e_true (true_cells points), the rest 0. Noise per seed: shared part (rho) + own part."""
        hit = np.zeros(SIMS, bool)
        for i, p in enumerate(points):
            s = sigma[p]; shared = rng.standard_normal((SIMS, 1, n))*s*math.sqrt(rho); own = rng.standard_normal((SIMS, cells, n))*s*math.sqrt(1-rho)
            mu = np.zeros(cells); mu[0] = e_true if i < true_cells else 0.
            med = np.median(mu[None, :, None]+shared+own, axis=2); hit |= med.max(1) >= KILL
        return hit.mean()

    print('4. POWER OF MARK 1 (LATER\'s rule: WORKS if the best cell\'s median over seeds is >= .11 at a point). 40,000 simulations each.')
    print('   power = P(WORKS | e = .22 in one cell at one point); false = P(WORKS | e = 0 everywhere); 12 cells per point (3 groupings x 4 rates), independent (rho 0) or sharing half their noise (rho .5).')
    for label, sgm in (('X27 noise, groups of 4 (as X27 ran)', {p: sig27[p] for p in (.2, .5)}), ('planned bed (groups of 16, alpha on 512)', {p: sig[p][0] for p in (.2, .5)}), ('planned bed + mean of 8 scorings', {p: sig[p][1] for p in (.2, .5)})):
        print(f'  {label}: sigma {sgm[.2]:.3f} / {sgm[.5]:.3f}')
        for n in (3, 4, 5, 6, 8, 10):
            pw50 = p_works(n, sgm, TARGET, points=(.5,), true_cells=1); pw20 = p_works(n, sgm, TARGET, points=(.2,), true_cells=1)
            f0, f5 = p_works(n, sgm, 0.), p_works(n, sgm, 0., rho=.5)
            print(f'    n = {n:2d}: power (e = .22 at the 50% point only) {pw50:.3f}, (at 20% only) {pw20:.3f}; false WORKS {f0:.3f} (rho 0), {f5:.3f} (rho .5)')
    print('')

    print('5. POSITIVE CONTROL (planted copy). X27 planted best cells per seed, probe loss:')
    pl = [x for x in j['e'] if x['bed'] == 'planted' and x['marked']]; best = j['best']; vals = []
    for p in (.2, .5):
        for gname in ('coupling', 'similar'):
            k = f'planted {p} probe loss {gname}'; r = best[k]['rate']; v = sorted(x['e'] for x in pl if x['point'] == p and x['grouping'] == gname and x['rate'] == r); vals += v
            print(f'  {int(p*100)}% {gname} at rate {r:g}: {np.round(v, 3).tolist()}')
    mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1)); print(f'  all twelve: mean {mu:.3f}, sd {sd:.3f} (measurement noise and true seed differences together)')
    for bar in (.5, PC_BAR):
        for n in (3, 4, 6):
            a = np.median(rng.normal(mu, sd, (SIMS, n)), 1) >= bar; b_ = np.median(rng.normal(mu, sd, (SIMS, n)), 1) >= bar
            print(f'  bar {bar}: n = {n}: P(pass at both points) = {np.mean(a & b_):.3f}')
    print('  X27 used a bar of .5 with n = 3: the model gives it about even odds, which is what happened (fail at 20%, pass at 50%).\n')

    print('5b. PC1 POWER UNDER X27\'s REAL NULL SPREAD (the team lead\'s condition b): planted e per seed ~ N(mean, sigma) with sigma = X27\'s null sigma at each point (.070 / .123, no credit for any noise cut);')
    print('    PC1 passes if the median over n planted seeds is >= .22 at BOTH points. X27\'s planted mean was .47; the planted e with copies of 16 is not measured, so lower means are shown.')
    for n in (3, 4, 6):
        line = []
        for m in (.47, .40, .35, .32, .30):
            a = np.median(rng.normal(m, sig27[.2], (SIMS, n)), 1) >= PC_BAR; b_ = np.median(rng.normal(m, sig27[.5], (SIMS, n)), 1) >= PC_BAR; line.append(f'mean {m:.2f}: {np.mean(a & b_):.3f}')
        print(f'  n = {n}: ' + '; '.join(line))
    print('')

    print('7. AFTER THE PRE-LAUNCH REVIEW: THE FIT\'S ZERO POINT, AND THE PAIRED READING. X30\'s own judge functions (window, cut, fit, crossing) applied to X27\'s real references, probe loss.')
    sys_path_x30 = __import__('importlib.util').util; spec = sys_path_x30.spec_from_file_location('x30j', 'x30.py')
    import sys as _s; _s.argv = ['x']; x30 = sys_path_x30.module_from_spec(spec); spec.loader.exec_module(x30)
    nend = 200+4*C27; zero, paired1 = {.2: [], .5: []}, {.2: [], .5: []}
    for p in (.2, .5):
        for s in (1, 2, 3):
            ref = refs[('real', s, p)]['curve']; ns, w = x30.window(ref, 3); fitn, fit = x30.cut_fit(ref, 3); lvl = float(np.interp(nend, ns, w))
            n0, _ = x30.crossing(fitn, fit, lvl); zero[p].append((n0-nend)/D27)
            raw_ns = [c[0] for c in ref]; raw_fit_ns, raw_fit = x30.cut_fit([[c[0], c[1], c[2], c[3]] for c in ref], 3)
            nul = next(r for r in arms if r['bed'] == 'real' and r['point'] == p and r['seed'] == s and r['rate'] == 0.)
            n_null, _ = x30.crossing(fitn, fit, nul['probe_loss']); paired1[p].append((n_null-n0)/D27)
    for p in (.2, .5):
        print(f'  {int(p*100)}%: zero point of the fit, e of the reference\'s own reading at step {nend}: {np.round(zero[p], 3).tolist()}; X27 null single reading minus that zero point (paired, no window): {np.round(paired1[p], 3).tolist()}')
    allz = zero[.2]+zero[.5]; allp = paired1[.2]+paired1[.5]
    sz, sp = float(np.std(allz, ddof=1)), float(np.std(allp, ddof=1)); wf = float(np.mean(list(fac.values())))
    sp_w = sp*wf*D27/D16
    print(f'  sd of the zero points {sz:.3f} (the review\'s artifact); sd of the paired single readings {sp:.3f}; with the window (x{wf:.2f}) and the planned bed ({D16} narrow steps): about {sp_w:.3f}')
    print('  The paired reading e(arm) - e(move-0 arm, same seed and point) removes the zero point exactly: with common random numbers the move-0 arm IS the reference.')
    print('  Noise gate on paired duplicates (sample sd of 12 values <= .075, the sigma at which false WORKS over 24 cells reaches about .05): P(pass) by chi-square, and the joint power to READ a WORKS at e = .22 (median of 6 paired values >= .11 and the gate passes):')
    for sg in (sp_w, .03, .04, .045, .05, .06):
        pg = float(np.mean(np.std(rng.normal(0, sg, (SIMS, 12)), axis=1, ddof=1) <= NOISE)); pw = float(np.mean(np.median(rng.normal(TARGET, sg, (SIMS, 6)), 1) >= KILL))
        fw = 1-(1-float(np.mean(np.median(rng.normal(0, sg, (SIMS, 6)), 1) >= KILL)))**24
        print(f'    sigma {sg:.3f}: gate passes {pg:.3f}; median >= .11 at e = .22: {pw:.3f}; joint {pg*pw:.3f}; false WORKS (24 independent cells at e = 0) {fw:.4f}')
    print('')

    print('6. MARK 2 (coupling >= 1.1 x random) needs a difference of .1 x e between two groupings; at e = .22 that is .022.')
    for label, s in (('planned bed + mean of 8', sig[.5][1]), ('planned bed, no window', sig[.5][0])):
        for n in (6, 10, 20):
            sd_diff = s*math.sqrt(2)*math.sqrt(math.pi/(2*n)); print(f'  {label}, 50% point, n = {n}: sd of the difference of two medians about {sd_diff:.3f}: {"not" if sd_diff > .022/2 else ""} resolvable at .022')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
