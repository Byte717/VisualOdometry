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
acc = collections.defaultdict(lambda: collections.defaultdict(list))
dl_abs = collections.defaultdict(lambda: collections.defaultdict(list))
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
    ell = {k: float(p[f'{k}_ell']) for k in arr}
    kc = {k: float(p[f'{k}_Kc_s']) - float(p[f'{k}_U_s']) for k in arr}  # = phi; Kc = U - phi
    for mo in ('U', 'K', 'Kc'):
        def x(k):
            return arr[k]['U'][m] - kc[k] if mo == 'Kc' else arr[k][mo][m]
        ab = lambda v: float(np.mean(np.abs(np.expm1(v))))
        acc[('L', mo)][f].append(ab(x('L')))
        acc[('Wu0', mo)][f].append(ab(x('Wu0')))
        acc[('b2u250', mo)][f].append(ab(x('b2u250')))
        acc[('Wu0dense+b2scale', mo)][f].append(ab(x('Wu0') - ell['Wu0'] + ell['b2u250']))
        acc[('b2dense+Wu0scale', mo)][f].append(ab(x('b2u250') - ell['b2u250'] + ell['Wu0']))
        acc[('Wu0-trainbias5.28', mo)][f].append(ab(x('Wu0') - 0.0528))
        acc[('Tu0-ellbias0.62', mo)][f].append(ab(x('Tu0') - 0.0062))
        acc[('Tu0', mo)][f].append(ab(x('Tu0')))
        acc[('b2u250-tscale', mo)][f].append(ab(x('b2u250') - ell['b2u250'] + ell['L']))
    for k in ('Wu0', 'b2u250', 'Tu0'):
        dl_abs[k][f].append(abs(ell[k] - ell['L']))
def lr(key, mo):
    return 100 * np.mean([math.log(np.mean(acc[(key, mo)][f]) / np.mean(acc[('L', mo)][f])) for f in fams])
print(f"{'row':22s} {'U':>7s} {'K':>7s} {'Kc':>7s}  (lp vs L; exact counterfactuals on the scale-head output; GT used only to score)")
for k in ['Wu0', 'b2u250', 'Wu0dense+b2scale', 'b2dense+Wu0scale', 'Wu0-trainbias5.28', 'b2u250-tscale', 'Tu0', 'Tu0-ellbias0.62']:
    print(f'{k:22s}', *[f'{lr(k, mo):+7.2f}' for mo in ('U', 'K', 'Kc')])
print('dev mean |Dl| (lp) per family', {k: {f: round(100 * np.mean(v[f]), 2) for f in fams} for k, v in dl_abs.items()})
