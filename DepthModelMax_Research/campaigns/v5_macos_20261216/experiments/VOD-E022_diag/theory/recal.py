import csv, math, collections, numpy as np
REPO = '/Users/Shared/Code/Projects/VisualOdometry'
D = REPO + '/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/cache/teacher_eval/heal'
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/e022diag/theory'
ROWS = {'L': ('VOD-E022_b2_heal_width_heads', 'L1200_dev'),
        'Tu0': ('VOD-E022_b1_heal_tied_heads', 'VOD-E022_b1_heal_tied_heads@u0000_dev'),
        'Wu0': ('VOD-E022_b2_heal_width_heads', 'VOD-E022_b2_heal_width_heads@u0000_dev'),
        'b2u250': ('VOD-E022_b2_heal_width_heads', 'VOD-E022_b2_heal_width_heads@u0250_dev')}
PF = {r['id']: r for r in csv.DictReader(open(f'{OUT}/per_frame.csv'))}
ids = sorted(PF); fams = sorted({PF[i]['family'] for i in ids})
lL = np.array([float(PF[i]['L_ell']) for i in ids])
g = {}
for s in ['Tu0', 'Wu0', 'b2u250']:
    lS = np.array([float(PF[i][f'{s}_ell']) for i in ids])
    out = {}
    for deg in (1, 3):
        c = np.polyfit(lS, lL, deg)       # DEV-FITTED (upper bound for a train-fitted 1-D recalibration)
        out[deg] = dict(zip(ids, np.polyval(c, lS)))
        res = np.polyval(c, lS) - lL
        print(f'{s:7s} deg{deg}: dev residual Dl sd {100*res.std():.2f} rms {100*np.sqrt((res**2).mean()):.2f} lp (before: rms {100*np.sqrt(((lS-lL)**2).mean()):.2f})')
    g[s] = out
acc = collections.defaultdict(lambda: collections.defaultdict(list))
for fid in ids:
    p = PF[fid]; f = p['family']
    arr = {}
    for k, (exp, row) in ROWS.items():
        z = np.load(f'{D}/{exp}/harness_reads__{row}/{fid}.npz')
        arr[k] = {m: z[m].astype(np.float64) for m in ('U', 'K')}
    m = np.ones_like(arr['L']['U'], bool)
    for k in arr:
        for mm in ('U', 'K'):
            m &= np.isfinite(arr[k][mm])
    ab = lambda v: float(np.mean(np.abs(np.expm1(v))))
    phi = {k: float(p[f'{k}_Kc_s']) - float(p[f'{k}_U_s']) for k in arr}
    for mo in ('U', 'K', 'Kc'):
        x = lambda k: arr[k]['U'][m] - phi[k] if mo == 'Kc' else arr[k][mo][m]
        acc[('L', mo)][f].append(ab(x('L')))
        for s in ['Tu0', 'Wu0', 'b2u250']:
            ls = float(p[f'{s}_ell'])
            acc[(s, mo)][f].append(ab(x(s)))
            for deg in (1, 3):
                acc[(f'{s} recal{deg}', mo)][f].append(ab(x(s) - ls + g[s][deg][fid]))
def lr(key, mo):
    return 100 * np.mean([math.log(np.mean(acc[(key, mo)][f]) / np.mean(acc[('L', mo)][f])) for f in fams])
for s in ['Tu0', 'Wu0', 'b2u250']:
    for k in [s, f'{s} recal1', f'{s} recal3']:
        print(f'{k:16s}', *[f'{mo}:{lr(k, mo):+7.2f}' for mo in ('U', 'K', 'Kc')])
