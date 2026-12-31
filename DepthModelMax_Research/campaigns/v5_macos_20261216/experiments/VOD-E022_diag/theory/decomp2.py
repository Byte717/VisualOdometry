"""Descriptive per-pixel decomposition of U/K/Kc errors for E022 rows (read-only; CPU; teacher-oracle / GT-oracle
counterfactuals are DIAGNOSTIC ONLY)."""
import csv, math, sys, json, collections
import numpy as np

REPO = '/Users/Shared/Code/Projects/VisualOdometry'
X = REPO + '/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
D = REPO + '/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/cache/teacher_eval/heal'
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/e022diag/theory'

ROWS = {  # label: (exp, row)
    'L': ('VOD-E022_b2_heal_width_heads', 'L1200_dev'),
    'B': ('VOD-E022_b2_heal_width_heads', 'B1200_dev'),
    'Tu0': ('VOD-E022_b1_heal_tied_heads', 'VOD-E022_b1_heal_tied_heads@u0000_dev'),
    'b1u100': ('VOD-E022_b1_heal_tied_heads', 'VOD-E022_b1_heal_tied_heads@u0100_dev'),
    'b1u250': ('VOD-E022_b1_heal_tied_heads', 'VOD-E022_b1_heal_tied_heads@u0250_dev'),
    'au250': ('VOD-E022_a_heal_tied_lr2e5', 'VOD-E022_a_heal_tied_lr2e5@u0250_dev'),
    'Wu0': ('VOD-E022_b2_heal_width_heads', 'VOD-E022_b2_heal_width_heads@u0000_dev'),
    'b2u100': ('VOD-E022_b2_heal_width_heads', 'VOD-E022_b2_heal_width_heads@u0100_dev'),
    'b2u250': ('VOD-E022_b2_heal_width_heads', 'VOD-E022_b2_heal_width_heads@u0250_dev'),
    'a2u250': ('VOD-E022_a2_heal_width_lr2e5', 'VOD-E022_a2_heal_width_lr2e5@u0250_dev'),
}


def load_pi(exp, row):
    r = collections.defaultdict(dict)
    for x in csv.DictReader(open(f'{X}/{exp}/harness_reads/{row}/per_image.csv')):
        r[x['id']][x['mode']] = x
    return r


def wmed_logscale(x):
    """AbsRel-optimal log correction s for log ratios x (metrics.optimal_log_scale: log wmedian(1/r; w=r))."""
    r = np.exp(x)
    inv = 1.0 / r
    o = np.argsort(inv)
    cw = np.cumsum(r[o])
    return math.log(inv[o][np.searchsorted(cw, 0.5 * cw[-1])])


def absrel(x):
    return float(np.mean(np.abs(np.expm1(x))))


PI = {k: load_pi(*v) for k, v in ROWS.items()}
ids = sorted(PI['L'])
fam = {i: PI['L'][i]['U']['family'] for i in ids}
grp = {i: PI['L'][i]['U']['group'] for i in ids}
recs = []
for n, fid in enumerate(ids):
    arr = {}
    for k, (exp, row) in ROWS.items():
        z = np.load(f'{D}/{exp}/harness_reads__{row}/{fid}.npz')
        arr[k] = {m: z[m].astype(np.float64) for m in ('U', 'K')}
    m = np.ones_like(arr['L']['U'], dtype=bool)
    for k in arr:
        for mm in ('U', 'K'):
            m &= np.isfinite(arr[k][mm])
    if m.sum() < 50:
        continue
    rec = dict(id=fid, family=fam[fid], group=grp[fid], n=int(m.sum()))
    xs = {}
    for k in arr:
        pu = PI[k][fid]
        kcf = float(pu['Kc']['kc_factor'])
        xs[k] = dict(U=arr[k]['U'][m], K=arr[k]['K'][m])
        xs[k]['Kc'] = xs[k]['U'] + math.log(kcf)
        rec[f'{k}_ell'] = float(pu['U']['log_metric_scale'])
        rec[f'{k}_phi'] = float(pu['U']['focal_log_err'])
        rec[f'{k}_tU'] = float(pu['U']['shift'])
        rec[f'{k}_tK'] = float(pu['K']['shift'])
        for mo in ('U', 'K', 'Kc'):
            x = xs[k][mo]
            s = wmed_logscale(x)
            rec[f'{k}_{mo}_raw'] = absrel(x)
            rec[f'{k}_{mo}_s'] = s
            rec[f'{k}_{mo}_orc'] = absrel(x + s)
            rec[f'{k}_{mo}_mlog'] = float(np.mean(x))
            rec[f'{k}_{mo}_sd'] = float(np.std(x))
    # counterfactuals for U (and K) of each subject vs L
    for k in arr:
        if k == 'L':
            continue
        dl = rec[f'{k}_ell'] - rec['L_ell']
        dp = rec[f'{k}_phi'] - rec['L_phi']
        xu = xs[k]['U']
        rec[f'{k}_U_cf_tscale'] = absrel(xu - dl)               # exact: teacher's scale-head output (teacher-oracle)
        rec[f'{k}_U_cf_tfocal'] = absrel(xu - dp)               # approx: teacher's focal, elasticity 1
        rec[f'{k}_U_cf_both'] = absrel(xu - dl - dp)
        for mo in ('U', 'K', 'Kc'):
            sS, sL = rec[f'{k}_{mo}_s'], rec[f'L_{mo}_s']
            rec[f'{k}_{mo}_cf_shapeS_globL'] = absrel(xs[k][mo] + sS - sL)
            rec[f'{k}_{mo}_cf_shapeL_globS'] = absrel(xs['L'][mo] + sL - sS)
            # pixelwise residual vs teacher prediction (log D_S - log D_L): global and shape parts
            dx = xs[k][mo] - xs['L'][mo]
            rec[f'{k}_{mo}_dvsL_mean'] = float(np.mean(dx))
            rec[f'{k}_{mo}_dvsL_sd'] = float(np.std(dx))
    recs.append(rec)
    if n % 20 == 0:
        print('frame', n, fid, file=sys.stderr, flush=True)

keys = list(recs[0].keys())
with open(f'{OUT}/per_frame.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in recs:
        w.writerow(r)
print('wrote', len(recs), 'frames')
