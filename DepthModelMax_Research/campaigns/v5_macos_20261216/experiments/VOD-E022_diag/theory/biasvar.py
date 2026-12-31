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
# family-level (dev) means of deviations, used as the "bias" (one constant per family would need family knowledge at test
# time; we use the POOLED dev mean = a single constant, which is what a train-fitted offset estimates)
def pooled_mean(key):
    return np.mean([np.mean([float(PF[i][key[0]]) - float(PF[i][key[1]]) for i in ids if PF[i]['family'] == f]) for f in fams])
acc = collections.defaultdict(lambda: collections.defaultdict(list))
for s in ['Tu0', 'Wu0', 'b2u250']:
    pass
bias_l = {s: pooled_mean((f'{s}_ell', 'L_ell')) for s in ['Tu0', 'Wu0', 'b2u250']}
bias_G = {s: -np.mean([np.mean([float(PF[i][f'{s}_U_s']) - float(PF[i]['L_U_s']) for i in ids if PF[i]['family'] == f]) for f in fams]) for s in ['Tu0', 'Wu0', 'b2u250']}
print('pooled dev bias of Dl:', {k: round(100 * v, 2) for k, v in bias_l.items()}, ' of DG^U:', {k: round(100 * v, 2) for k, v in bias_G.items()})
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
            dl = float(p[f'{s}_ell']) - float(p['L_ell'])
            dG = -(float(p[f'{s}_U_s']) - float(p['L_U_s']))   # U global deviation (applied in every readout as a test)
            acc[(s, mo)][f].append(ab(x(s)))
            acc[(s + ' ell->L', mo)][f].append(ab(x(s) - dl))
            acc[(s + ' ell bias only', mo)][f].append(ab(x(s) - bias_l[s]))
            acc[(s + ' ell var only', mo)][f].append(ab(x(s) - (dl - bias_l[s])))
            if mo == 'U':
                acc[(s + ' GU bias only', mo)][f].append(ab(x(s) - bias_G[s]))
                acc[(s + ' GU var only', mo)][f].append(ab(x(s) - (dG - bias_G[s])))
def lr(key, mo):
    return 100 * np.mean([math.log(np.mean(acc[(key, mo)][f]) / np.mean(acc[('L', mo)][f])) for f in fams])
for s in ['Tu0', 'Wu0', 'b2u250']:
    for v in ['', ' ell->L', ' ell bias only', ' ell var only', ' GU bias only', ' GU var only']:
        k = s + v
        print(f'{k:24s}', *[f'{mo}:{lr(k, mo):+7.2f}' if (k, mo) in acc else f'{mo}:   n/a ' for mo in ('U', 'K', 'Kc')])
