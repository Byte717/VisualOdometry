import csv, math, collections, numpy as np
REPO = '/Users/Shared/Code/Projects/VisualOdometry'
D = REPO + '/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/cache/teacher_eval/heal'
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/e022diag/theory'
ROWS = {'L': ('VOD-E022_b2_heal_width_heads', 'L1200_dev'),
        'Wu0': ('VOD-E022_b2_heal_width_heads', 'VOD-E022_b2_heal_width_heads@u0000_dev'),
        'b2u250': ('VOD-E022_b2_heal_width_heads', 'VOD-E022_b2_heal_width_heads@u0250_dev')}
PF = {r['id']: r for r in csv.DictReader(open(f'{OUT}/per_frame.csv'))}
ids = sorted(PF); fams = sorted({PF[i]['family'] for i in ids})
vals = collections.defaultdict(dict)
for fid in ids:
    p = PF[fid]
    arr = {}
    for k, (exp, row) in ROWS.items():
        z = np.load(f'{D}/{exp}/harness_reads__{row}/{fid}.npz')
        arr[k] = {m: z[m].astype(np.float64) for m in ('U', 'K')}
    m = np.ones_like(arr['L']['U'], bool)
    for k in arr:
        for mm in ('U', 'K'):
            m &= np.isfinite(arr[k][mm])
    ab = lambda v: float(np.mean(np.abs(np.expm1(v))))
    ell = {k: float(p[f'{k}_ell']) for k in arr}
    for mo in ('U', 'K'):
        x = lambda k: arr[k][mo][m]
        vals[('L', mo)][fid] = ab(x('L'))
        vals[('Wu0', mo)][fid] = ab(x('Wu0'))
        vals[('b2u250', mo)][fid] = ab(x('b2u250'))
        vals[('WdBs', mo)][fid] = ab(x('Wu0') - ell['Wu0'] + ell['b2u250'])
        vals[('BdWs', mo)][fid] = ab(x('b2u250') - ell['b2u250'] + ell['Wu0'])
rng = np.random.default_rng(20261224); NB = 10000
groups = collections.defaultdict(lambda: collections.defaultdict(list))
for i, fid in enumerate(ids):
    groups[PF[fid]['family']][PF[fid]['group']].append(i)
draws = [(f, list(groups[f].values()), rng.integers(0, len(groups[f]), size=(NB, len(groups[f])))) for f in fams]
def paired(a, b, mo):
    """pooled family-mean log ratio a vs b, group bootstrap."""
    va = np.array([vals[(a, mo)][i] for i in ids]); vb = np.array([vals[(b, mo)][i] for i in ids])
    pt = 100 * np.mean([math.log(va[[j for g in groups[f].values() for j in g]].mean() / vb[[j for g in groups[f].values() for j in g]].mean()) for f in fams])
    tot = np.zeros(NB)
    for f, gl, idx in draws:
        sa = np.array([va[g].sum() for g in gl]); sb = np.array([vb[g].sum() for g in gl])
        tot += np.log(sa[idx].sum(1) / sb[idx].sum(1))
    tot = 100 * tot / len(fams)
    return f'{pt:+6.2f} [{np.percentile(tot, 5):+6.2f}, {np.percentile(tot, 95):+6.2f}]'
for a, b in [('WdBs', 'b2u250'), ('WdBs', 'Wu0'), ('BdWs', 'Wu0'), ('BdWs', 'b2u250'), ('b2u250', 'Wu0')]:
    print(f'{a:7s} vs {b:7s}', 'U', paired(a, b, 'U'), ' K', paired(a, b, 'K'))
