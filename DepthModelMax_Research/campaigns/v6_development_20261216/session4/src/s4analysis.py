"""Session-4 analysis helpers: per-run held-out metrics vs T0 / constant / T1 / ensemble, gate evaluation. Pure numpy over saved predictions and the session-1/2 caches."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from depthModelMax.v6 import campaign as C, cachedata as cd, robust as R
from depthModelMax.v6.cache import N_PIX

S4 = C.CAMPAIGN / 'session4'
EXP = S4 / 'experiments'
ADEQUATE = ('arkit_ipad', 'av2_ring', 'sun_kv1', 'sun_kv2', 'sun_realsense')
_cache = {}


def load_run(run_id):
    z = np.load(EXP / run_id / 'predictions.npz', allow_pickle=True)
    d = {k: z[k] for k in z.files}
    d['config'] = json.loads((EXP / run_id / 'config.json').read_text())
    return d


def baseline(view_ids, foundation='A.vitb'):
    V = len(view_ids)
    out = {k: np.full((V, N_PIX), np.nan, np.float32) for k in ('logD_u', 'logD_k', 'gt')}
    for i, v in enumerate(view_ids):
        z = np.load(C.SCRATCH / 'cache' / foundation / f'{v}.npz')
        n = len(z['gt'])
        out['logD_u'][i, :n], out['logD_k'][i, :n], out['gt'][i, :n] = z['logD_u'], z['logD_k'], z['gt']
    return out


def cohort():
    if 'co' not in _cache:
        from depthModelMax.v6 import s2cohort as S2
        _cache['co'] = S2.Cohort2('A.vitb', views=('orig',), buckets=('train', 'dev'), load_tokens=False)
    return _cache['co']


def best_constant(fit_mask, regime='U'):
    co = cohort()
    logD = co.logD_u if regime == 'U' else co.logD_k
    cs = np.linspace(-0.4, 0.6, 201)
    m = fit_mask
    vals = [np.nanmean(cd.absrel_rows(logD[m], co.gt[m], c)) for c in cs]
    return float(cs[int(np.argmin(vals))])


def fold_constant(scheme, unit, regime='U'):
    co = cohort()
    key = co.family if scheme == 'lofo' else co.dataset
    fit = (co.bucket == 'train') & (key != unit)
    return best_constant(fit, regime)


def t1_logD(view_ids, regime='U', family_key=None):
    """Session-2 LOFO ERM head (3-seed mean of the log-scale correction), applied to the cached T0 depths of the requested views."""
    co = cohort()
    z = np.load(C.CAMPAIGN / 'session2' / 'experiments' / f'V6S2-07base_family_A.vitb_{regime}' / 'per_view_predictions.npz', allow_pickle=True)
    pos = {v: i for i, v in enumerate(z['view_id'])}
    ys = {}
    for k in z.files:
        if k.startswith('C|R0|'):
            _, _, seed, fam = k.split('|')
            for idx, y in zip(z[k][0].astype(int), z[k][1]):
                ys.setdefault(int(idx), []).append(y)
    y = np.array([np.mean(ys[pos[v]]) if pos[v] in ys else np.nan for v in view_ids])
    return y


def view_arrays(logD_u, logD_k, gt):
    ystar = cd.oracle_log_scale(logD_u, gt)
    e = logD_u.astype(np.float64) - np.log(gt.astype(np.float64))
    return {'U': cd.absrel_rows(logD_u, gt), 'K': cd.absrel_rows(logD_k, gt), 'aligned_U': cd.absrel_rows(logD_u, gt, np.where(np.isfinite(ystar), ystar, 0)),
            'si_U': np.sqrt(np.nanvar(e, axis=1)), 'bias_U': np.nanmean(e, axis=1), 'ystar': ystar}


def run_table(run_id, n_boot=1000, seed=0, with_controls=True):
    """Per-family rows (U and K) for a finished run vs T0, with controls on the same views. Returns dict regime -> (rows, agg)."""
    r = load_run(run_id)
    vid, fam, gk = r['view_id'], r['family'], r['gkey']
    b = baseline(vid)
    mA = view_arrays(r['logD_u'], r['logD_k'], r['gt'])
    bA = view_arrays(b['logD_u'], b['logD_k'], b['gt'])
    out = {'views': len(vid)}
    cfg = r['config']
    ok = np.isfinite(mA['U']) & np.isfinite(bA['U'])
    for reg in ('U', 'K'):
        rows, agg = R.cluster_boot(bA[reg], mA[reg], fam, gk, ok & np.isfinite(mA[reg]), n=n_boot, seed=seed)
        out[reg] = (rows, agg)
    rows_al, agg_al = R.cluster_boot(bA['aligned_U'], mA['aligned_U'], fam, gk, ok, n=n_boot, seed=seed)
    rows_si, _ = R.cluster_boot(bA['si_U'], mA['si_U'], fam, gk, ok & np.isfinite(mA['si_U']), n=n_boot, seed=seed)
    out['aligned_U'] = (rows_al, agg_al); out['si_U'] = rows_si
    if with_controls:
        unit, scheme = cfg['unit'], cfg['scheme']
        if scheme in ('lofo', 'lodo'):
            for reg in ('U', 'K'):
                c = fold_constant(scheme, unit, reg)
                arc = cd.absrel_rows(b['logD_u' if reg == 'U' else 'logD_k'], b['gt'], c)
                rows_c, agg_c = R.cluster_boot(bA[reg], arc, fam, gk, ok, n=n_boot, seed=seed)
                out[f'const_{reg}'] = (rows_c, agg_c, c)
            if scheme == 'lofo':
                for reg in ('U', 'K'):
                    y = t1_logD(vid, reg)
                    lg = b['logD_u' if reg == 'U' else 'logD_k']
                    ar1 = cd.absrel_rows(lg, b['gt'], np.where(np.isfinite(y), y, 0))
                    rows_1, agg_1 = R.cluster_boot(bA[reg], ar1, fam, gk, ok & np.isfinite(y), n=n_boot, seed=seed)
                    out[f't1_{reg}'] = (rows_1, agg_1)
    return out


def headline(run_id, n_boot=500):
    t = run_table(run_id, n_boot=n_boot)
    h = {'run': run_id, 'n_views': t['views']}
    for reg in ('U', 'K'):
        rows, agg = t[reg]
        h[f'rel_{reg}'] = {f: round(r['rel'], 4) for f, r in rows.items()}
        h[f'ci_{reg}'] = {f: [round(r['ci_lo'], 4), round(r['ci_hi'], 4)] for f, r in rows.items()}
        h[f'base_{reg}'] = {f: round(r['base'], 4) for f, r in rows.items()}
        h[f'model_{reg}'] = {f: round(r['model'], 4) for f, r in rows.items()}
        if f'const_{reg}' in t:
            h[f'const_rel_{reg}'] = {f: round(r['rel'], 4) for f, r in t[f'const_{reg}'][0].items()}
        if f't1_{reg}' in t:
            h[f't1_rel_{reg}'] = {f: round(r['rel'], 4) for f, r in t[f't1_{reg}'][0].items()}
    h['rel_aligned_U'] = {f: round(r['rel'], 4) for f, r in t['aligned_U'][0].items()}
    h['rel_si_geom_U'] = {f: round(r['rel'], 4) for f, r in t['si_U'].items()}
    return h


def main(argc, *argv):
    for rid in argv[1:argc]:
        print(json.dumps(headline(rid), indent=1))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))


def transfer_diag(run_id, regime='U'):
    """Does the adapted model carry TRANSFERABLE image-level metric information, or only a dataset intercept? (diagnostic; uses GT only to build y*)
    Per held-out family: a_i = median_u(logD_model - logD_T0) is the correction the model applied to view i; y*_i the AbsRel-optimal oracle log-scale of T0.
    Reports mean applied correction vs mean y*, within-family corr(a, y*), OLS slope of y* on a (1 = ideal), and AbsRel of T0, the model, the model with its family-mean correction
    REMOVED (`recentred`: image-level residual only), and with the intercept replaced by the oracle mean (`oracle_intercept`)."""
    r = load_run(run_id)
    b = baseline(r['view_id'])
    key = 'logD_u' if regime == 'U' else 'logD_k'
    a = np.nanmedian(r[key] - b[key], axis=1)
    ys = cd.oracle_log_scale(b[key], b['gt'])
    out = {}
    for f in sorted(set(r['family'])):
        m = (r['family'] == f) & np.isfinite(a) & np.isfinite(ys)
        if m.sum() < 5:
            continue
        am, ym = a[m], ys[m]
        slope = float(np.cov(am, ym)[0, 1] / max(np.var(am, ddof=1), 1e-12))
        ar0 = np.nanmean(cd.absrel_rows(b[key][m], b['gt'][m]))
        arm = np.nanmean(cd.absrel_rows(r[key][m], b['gt'][m]))
        arc = np.nanmean(cd.absrel_rows(r[key][m], b['gt'][m], -am.mean()))
        aro = np.nanmean(cd.absrel_rows(r[key][m], b['gt'][m], -am.mean() + ym.mean()))
        out[f] = {'n': int(m.sum()), 'mean_applied': float(am.mean()), 'mean_oracle_ystar': float(ym.mean()), 'sd_applied': float(am.std()), 'sd_ystar': float(ym.std()),
                  'corr': float(np.corrcoef(am, ym)[0, 1]) if am.std() > 0 else float('nan'), 'slope': slope, 'absrel_T0': float(ar0), 'absrel_model': float(arm),
                  'absrel_recentred': float(arc), 'absrel_oracle_intercept': float(aro), 'rel_model': float(arm / ar0 - 1), 'rel_recentred': float(arc / ar0 - 1), 'rel_oracle_intercept': float(aro / ar0 - 1)}
    return out
