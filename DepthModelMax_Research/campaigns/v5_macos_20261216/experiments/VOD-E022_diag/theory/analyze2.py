import csv, math, collections, numpy as np
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/e022diag/theory'
R = list(csv.DictReader(open(f'{OUT}/per_frame.csv')))
for r in R:
    for k in list(r):
        if k not in ('id', 'family', 'group'):
            r[k] = float(r[k])
fams = sorted({r['family'] for r in R})
groups = collections.defaultdict(lambda: collections.defaultdict(list))
for i, r in enumerate(R):
    groups[r['family']][r['group']].append(i)
rng = np.random.default_rng(20261224)
NB = 10000
# bootstrap index draws: per family resample groups
draws = []
for f in fams:
    gl = list(groups[f].values())
    G = len(gl)
    idx = rng.integers(0, G, size=(NB, G))
    draws.append((f, gl, idx))
print('n frames', len(R), 'families', {f: len(groups[f]) for f in fams}, 'groups total', sum(len(groups[f]) for f in fams))


def famw(vals_fn):
    """equal-weight over families of frame means."""
    out = []
    for f in fams:
        v = [vals_fn(r) for r in R if r['family'] == f]
        out.append(np.mean(v))
    return out


def lr(colS, colL):
    a = famw(lambda r: r[colS]); b = famw(lambda r: r[colL])
    return 100 * np.mean([math.log(x / y) for x, y in zip(a, b)])


def lr_boot(colS, colL):
    vS = np.array([r[colS] for r in R]); vL = np.array([r[colL] for r in R])
    tot = np.zeros(NB)
    for f, gl, idx in draws:
        sS = np.array([vS[g].sum() for g in gl]); sL = np.array([vL[g].sum() for g in gl]); n = np.array([len(g) for g in gl])
        num = sS[idx].sum(1); den = sL[idx].sum(1); nn = n[idx].sum(1)
        tot += np.log((num / nn) / (den / nn))
    tot = 100 * tot / len(fams)
    return lr(colS, colL), np.percentile(tot, 5), np.percentile(tot, 95)


def mean_boot(fn):
    v = np.array([fn(r) for r in R])
    tot = np.zeros(NB)
    for f, gl, idx in draws:
        s = np.array([v[g].sum() for g in gl]); n = np.array([len(g) for g in gl])
        tot += s[idx].sum(1) / n[idx].sum(1)
    tot /= len(fams)
    pt = np.mean(famw(fn))
    return pt, np.percentile(tot, 5), np.percentile(tot, 95)


def fmt(t):
    return f'{t[0]:+6.2f} [{t[1]:+6.2f},{t[2]:+6.2f}]'


subs = ['B', 'Tu0', 'b1u100', 'b1u250', 'au250', 'Wu0', 'b2u100', 'b2u250', 'a2u250']
print('\n== Pooled log-ratio vs L (lp), common mask over all 10 rows; [5th,95th] group bootstrap')
print(f"{'row':8s} {'U raw':>24s} {'U oracle':>24s} {'K raw':>24s} {'Kc raw':>24s}")
for s in subs:
    print(f'{s:8s}', fmt(lr_boot(f'{s}_U_raw', 'L_U_raw')), fmt(lr_boot(f'{s}_U_orc', 'L_U_orc')),
          fmt(lr_boot(f'{s}_K_raw', 'L_K_raw')), fmt(lr_boot(f'{s}_Kc_raw', 'L_Kc_raw')))

print('\n== U counterfactuals (lp vs L raw U). tscale = teacher scale-head output (EXACT, teacher-oracle diag);'
      ' tfocal = teacher focal at elasticity 1 (approx); shapeS_globL = own GT-aligned residual + teacher global offset')
print(f"{'row':8s} {'actual':>8s} {'tscale':>8s} {'tfocal':>8s} {'both':>8s} {'shpS+gL':>8s} {'shpL+gS':>8s} {'oracle':>8s}")
for s in subs:
    print(f'{s:8s}', *[f'{lr(c, "L_U_raw"):+8.2f}' for c in [f'{s}_U_raw', f'{s}_U_cf_tscale', f'{s}_U_cf_tfocal', f'{s}_U_cf_both',
                                                                f'{s}_U_cf_shapeS_globL', f'{s}_U_cf_shapeL_globS']],
          f'{lr(f"{s}_U_orc", "L_U_orc"):+8.2f}')
print('\n== same for K and Kc: actual, shapeS+globL, shapeL+globS, oracle')
for mo in ('K', 'Kc'):
    for s in subs:
        print(mo, f'{s:8s}', *[f'{lr(c, f"L_{mo}_raw"):+8.2f}' for c in [f'{s}_{mo}_raw', f'{s}_{mo}_cf_shapeS_globL', f'{s}_{mo}_cf_shapeL_globS']],
              f'{lr(f"{s}_{mo}_orc", f"L_{mo}_orc"):+8.2f}')

print('\n== Global-error components (lp; family-equal means). G^c = -s^c (global log error vs GT); D = deviation from teacher L')
print('teacher L: mean|G^U| %.2f  mean|G^K| %.2f  mean|G^Kc| %.2f  rms phi %.2f  mean phi %+.2f  ' % (
    100 * np.mean(famw(lambda r: abs(r['L_U_s']))), 100 * np.mean(famw(lambda r: abs(r['L_K_s']))),
    100 * np.mean(famw(lambda r: abs(r['L_Kc_s']))), 100 * math.sqrt(np.mean(famw(lambda r: r['L_phi'] ** 2))),
    100 * np.mean(famw(lambda r: r['L_phi']))))
for f in fams:
    rr = [r for r in R if r['family'] == f]
    GU = np.array([-r['L_U_s'] for r in rr]); ph = np.array([r['L_phi'] for r in rr]); GK = np.array([-r['L_K_s'] for r in rr])
    GKc = GU - ph
    print(f'  L {f:12s} n={len(rr):3d} mean G^U {100*GU.mean():+6.2f} sd {100*GU.std():5.2f} | phi mean {100*ph.mean():+6.2f} sd {100*ph.std():5.2f} | G^Kc mean {100*GKc.mean():+6.2f} sd {100*GKc.std():5.2f} | G^K mean {100*GK.mean():+6.2f} sd {100*GK.std():5.2f} | corr(G^Kc,phi) {np.corrcoef(GKc,ph)[0,1]:+.2f}')
print(f"{'row':8s} {'rms Dl':>7s} {'rms Dphi':>8s} {'rms DGU':>7s} {'rms DGKc':>8s} {'rms DGK':>7s} {'rms Dlev':>8s} {'c(Dl,Dlev)':>10s} {'c(DGKc,Dphi)':>12s} {'m|GU|':>6s} {'m|GKc|':>6s} {'m|GK|':>6s} {'mean Dl':>7s} {'mean Dphi':>9s} {'mean DGU':>8s}")
for s in subs:
    def rms(fn):
        return 100 * math.sqrt(np.mean(famw(lambda r: fn(r) ** 2)))
    Dl = lambda r: r[f'{s}_ell'] - r['L_ell']
    Dp = lambda r: r[f'{s}_phi'] - r['L_phi']
    DGU = lambda r: -(r[f'{s}_U_s'] - r['L_U_s'])
    DGKc = lambda r: -(r[f'{s}_Kc_s'] - r['L_Kc_s'])
    DGK = lambda r: -(r[f'{s}_K_s'] - r['L_K_s'])
    Dlev = lambda r: DGU(r) - Dl(r)
    a = np.array([Dl(r) for r in R]); b = np.array([Dlev(r) for r in R]); c = np.array([DGKc(r) for r in R]); d = np.array([Dp(r) for r in R])
    print(f'{s:8s} {rms(Dl):7.2f} {rms(Dp):8.2f} {rms(DGU):7.2f} {rms(DGKc):8.2f} {rms(DGK):7.2f} {rms(Dlev):8.2f} {np.corrcoef(a,b)[0,1]:+10.2f} {np.corrcoef(c,d)[0,1]:+12.2f}'
          f" {100*np.mean(famw(lambda r: abs(r[f'{s}_U_s']))):6.2f} {100*np.mean(famw(lambda r: abs(r[f'{s}_Kc_s']))):6.2f} {100*np.mean(famw(lambda r: abs(r[f'{s}_K_s']))):6.2f}"
          f' {100*np.mean(famw(Dl)):+7.2f} {100*np.mean(famw(Dp)):+9.2f} {100*np.mean(famw(DGU)):+8.2f}')

print('\n== check identity s^Kc = s^U + phi (max abs diff):', max(abs(r['L_Kc_s'] - (r['L_U_s'] + r['L_phi'])) for r in R),
      '(phi from csv vs log kc_factor differ only by focal convention)')

# Variance decomposition of the U global error vs GT: G^U = G^Kc + phi, for each row
print('\n== Var/MS decomposition of global log error vs GT (lp^2, family-equal mean squares): MS(G^U) = MS(G^Kc) + MS(phi) + 2 E[G^Kc phi]')
for s in ['L'] + subs:
    GU = lambda r: -r[f'{s}_U_s']; ph = lambda r: r[f'{s}_phi']; GKc = lambda r: -r[f'{s}_U_s'] - r[f'{s}_phi']
    ms = lambda fn: 1e4 * np.mean(famw(fn))
    print(f'{s:8s} MS(G^U) {ms(lambda r: GU(r)**2):7.1f} = MS(G^Kc) {ms(lambda r: GKc(r)**2):7.1f} + MS(phi) {ms(lambda r: ph(r)**2):7.1f} + 2cov {2*ms(lambda r: GKc(r)*ph(r)):+7.1f} | MS(G^K) {ms(lambda r: r[f"{s}_K_s"]**2):7.1f} | mean sd_shape(U) {100*np.mean(famw(lambda r: r[f"{s}_U_sd"])):5.2f}')

# Paired changes heal u250 vs u0 for key quantities, with bootstrap
print('\n== paired change u250 - u0 (bootstrap 5/95): mean |Dl|, mean |Dphi|, mean|DGU|, mean |DGKc| (lp, deviations from teacher)')
for a0, a1 in [('Wu0', 'b2u250'), ('Wu0', 'a2u250'), ('Tu0', 'b1u250'), ('Tu0', 'au250'), ('Wu0', 'b2u100')]:
    for nm, fn in [('|Dl|', lambda r, s: abs(r[f'{s}_ell'] - r['L_ell'])), ('|Dphi|', lambda r, s: abs(r[f'{s}_phi'] - r['L_phi'])),
                   ('|DGU|', lambda r, s: abs(r[f'{s}_U_s'] - r['L_U_s'])), ('|DGKc|', lambda r, s: abs(r[f'{s}_Kc_s'] - r['L_Kc_s'])),
                   ('|DGK|', lambda r, s: abs(r[f'{s}_K_s'] - r['L_K_s'])),
                   ('|s_U|', lambda r, s: abs(r[f'{s}_U_s'])), ('|s_Kc|', lambda r, s: abs(r[f'{s}_Kc_s']))]:
        t = mean_boot(lambda r: 100 * (fn(r, a1) - fn(r, a0)))
        print(f'  {a1}-{a0} {nm:7s} {fmt(t)}   (u0 level {100*np.mean(famw(lambda r: fn(r, a0))):.2f}, after {100*np.mean(famw(lambda r: fn(r, a1))):.2f})')
