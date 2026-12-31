"""Counterfactual curves on the per-pixel dumps (DIAGNOSTIC; teacher-relative shifts; GT only for scoring)."""
import csv, math, collections, numpy as np, sys
sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/e022diag/theory')
REPO = '/Users/Shared/Code/Projects/VisualOdometry'
X = REPO + '/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
D = REPO + '/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/cache/teacher_eval/heal'
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/e022diag/theory'
ROWS = {'L': ('VOD-E022_b2_heal_width_heads', 'L1200_dev'),
        'Tu0': ('VOD-E022_b1_heal_tied_heads', 'VOD-E022_b1_heal_tied_heads@u0000_dev'),
        'b1u250': ('VOD-E022_b1_heal_tied_heads', 'VOD-E022_b1_heal_tied_heads@u0250_dev'),
        'Wu0': ('VOD-E022_b2_heal_width_heads', 'VOD-E022_b2_heal_width_heads@u0000_dev'),
        'b2u250': ('VOD-E022_b2_heal_width_heads', 'VOD-E022_b2_heal_width_heads@u0250_dev'),
        'a2u250': ('VOD-E022_a2_heal_width_lr2e5', 'VOD-E022_a2_heal_width_lr2e5@u0250_dev')}
PF = {r['id']: r for r in csv.DictReader(open(f'{OUT}/per_frame.csv'))}
ids = sorted(PF)
fam = {i: PF[i]['family'] for i in ids}
fams = sorted(set(fam.values()))
offsets = np.arange(-10, 10.5, 1.0) / 100
lams = [0, 0.25, 0.5, 0.75, 1.0]
acc = collections.defaultdict(lambda: collections.defaultdict(list))
for fid in ids:
    p = PF[fid]
    arr = {}
    for k, (exp, row) in ROWS.items():
        z = np.load(f'{D}/{exp}/harness_reads__{row}/{fid}.npz')
        arr[k] = {m: z[m].astype(np.float64) for m in ('U', 'K')}
    # use the SAME common mask as decomp2 (over 10 rows) is not reproducible here without all rows; use mask over these 6 rows
    m = np.ones_like(arr['L']['U'], bool)
    for k in arr:
        for mm in ('U', 'K'):
            m &= np.isfinite(arr[k][mm])
    xs = {k: arr[k]['U'][m] for k in arr}
    f = fam[fid]
    for c in offsets:
        acc[('L_off', round(c, 2))][f].append(np.mean(np.abs(np.expm1(xs['L'] + c))))
        acc[('Wu0_off', round(c, 2))][f].append(np.mean(np.abs(np.expm1(xs['Wu0'] + c))))
    acc[('L', 0)][f].append(np.mean(np.abs(np.expm1(xs['L']))))
    for s in ['Tu0', 'b1u250', 'Wu0', 'b2u250', 'a2u250']:
        dl = float(p[f'{s}_ell']) - float(p['L_ell'])
        sS, sL = float(p[f'{s}_U_s']), float(p['L_U_s'])
        for lam in lams:
            # shrink the whole global deviation (GT-aligned definition) by lam
            acc[(s + '_glob', lam)][f].append(np.mean(np.abs(np.expm1(xs[s] + (1 - lam) * (sS - sL)))))
            # shrink only the scale-head deviation
            acc[(s + '_ell', lam)][f].append(np.mean(np.abs(np.expm1(xs[s] - (1 - lam) * dl))))
    # train-calibrated constant scale offset for Wu0 (ALG2 synthesis: W-ridge train bias +5.28 lp on 24 train fid frames)
    acc[('Wu0_trainbias', 0)][f].append(np.mean(np.abs(np.expm1(xs['Wu0'] - 0.0528))))
    acc[('Wu0_devbias', 0)][f].append(np.mean(np.abs(np.expm1(xs['Wu0'] - 0.0351))))
def lr(key, ref=('L', 0)):
    return 100 * np.mean([math.log(np.mean(acc[key][f]) / np.mean(acc[ref][f])) for f in fams])
def lrf(key, f, ref=('L', 0)):
    return 100 * math.log(np.mean(acc[key][f]) / np.mean(acc[ref][f]))
print('Teacher U raw vs constant log-depth offset c (lp), pooled and per family [ARKit, Argo, Tasko]:')
for c in offsets:
    k = ('L_off', round(c, 2))
    print(f'  c={100*c:+5.1f}  pooled {lr(k):+6.2f}   ', ' '.join(f'{lrf(k, f):+6.2f}' for f in fams), '   Wu0+c pooled', f"{lr(('Wu0_off', round(c, 2))):+6.2f}")
print('\nU raw vs L when the subject global deviation (vs teacher) is scaled by lam (lam=1 actual, 0 = teacher global):')
for s in ['Tu0', 'b1u250', 'Wu0', 'b2u250', 'a2u250']:
    print(f'  {s:7s} glob:', ' '.join(f'l={l}:{lr((s + "_glob", l)):+6.2f}' for l in lams))
    print(f'  {s:7s} ell :', ' '.join(f'l={l}:{lr((s + "_ell", l)):+6.2f}' for l in lams), '   per family @l=0 ell:', ' '.join(f'{lrf((s + "_ell", 0), f):+6.2f}' for f in fams))
print('\nWu0 with a constant scale-head offset: train-calibrated (-5.28 lp):', f"{lr(('Wu0_trainbias', 0)):+6.2f}", ' dev-oracle (-3.51):', f"{lr(('Wu0_devbias', 0)):+6.2f}", ' actual:', f"{lr(('Wu0_glob', 1.0)):+6.2f}")
