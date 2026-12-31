"""Teacher-l counterfactual (cf_e023.py method, VOD-E022_diag/synth) on the E024 rows (T0, TB0, HYB221, HYBiso) vs
E024's in-run L. DESCRIPTIVE / DIAGNOSTIC ONLY (uses the teacher's scale-head output at test time; GT used only to
score). Adds per-family values and a family-stratified group bootstrap of (tscale - actual) for U."""
import csv, json, sys
import numpy as np
from pathlib import Path
EXP = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E024_eval')
DUMP = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/cache/teacher_eval')


def load(lab):
    pi = {}
    for r in csv.DictReader(open(EXP / lab / 'per_image.csv')):
        pi.setdefault(r['id'], {})[r['mode']] = r
    d = {}
    for i, m in pi.items():
        z = np.load(DUMP / f'VOD-E024_eval__{lab}' / f'{i}.npz')
        d[i] = dict(fam=m['U']['family'], grp=m['U']['group'], eU=z['U'].astype(np.float64), eK=z['K'].astype(np.float64),
                    l=float(m['U']['log_metric_scale']), fle=float(m['U']['focal_log_err']))
    return d


def ar(e):
    return float(np.mean(np.abs(np.expm1(e))))


def main(argc: int, *argv: str) -> int:
    L = load('L1200_dev')
    ids = sorted(L)
    fams = sorted({L[i]['fam'] for i in ids})

    def fam_lr(a, b, sel=None):
        sel = sel or ids
        out = {}
        for f in fams:
            fi = [i for i in sel if L[i]['fam'] == f]
            out[f] = 100 * np.log(np.mean([a[i] for i in fi]) / np.mean([b[i] for i in fi]))
        return out

    def pim(R, mode, sh):
        o = {}
        for i in ids:
            x = R[i]
            e = x['eU'] if mode == 'U' else (x['eK'] if mode == 'K' else x['eU'] - x['fle'])
            o[i] = ar(e + sh(i))
        return o

    base = {m: pim(L, m, lambda i: 0.0) for m in ('U', 'K', 'Kc')}
    rng = np.random.default_rng(20261224)
    groups = {f: sorted({L[i]['grp'] for i in ids if L[i]['fam'] == f}) for f in fams}
    res = {}
    rows = dict(T0='vitl-F9r101w+ps+rma7b4c1693e_dev', TB0='vitl-F9r101w+ps+rma7b4c1693e+wb0_dev',
                HYB221='vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev',
                HYBiso='vitl-F9r101w+ps+rm7ab39d1ed7+mp288c41457d+wb0_dev')
    for name, lab in rows.items():
        S = load(lab)
        dl = {i: S[i]['l'] - L[i]['l'] for i in ids}
        b = float(np.mean(list(dl.values())))
        rec = dict(dlms_mean=100 * b, dlms_rms=100 * float(np.sqrt(np.mean([v * v for v in dl.values()]))),
                   dlms_mean_by_family={f: 100 * float(np.mean([dl[i] for i in ids if L[i]['fam'] == f])) for f in fams})
        for m in ('U', 'K', 'Kc'):
            act, ts = pim(S, m, lambda i: 0.0), pim(S, m, lambda i: -dl[i])
            var_only = pim(S, m, lambda i: -(dl[i] - b))
            fa, ft, fv = fam_lr(act, base[m]), fam_lr(ts, base[m]), fam_lr(var_only, base[m])
            rec[m] = dict(actual=float(np.mean(list(fa.values()))), tscale=float(np.mean(list(ft.values()))),
                          var_only=float(np.mean(list(fv.values()))), actual_by_family=fa, tscale_by_family=ft)
            if m == 'U':        # family-stratified group bootstrap of (tscale - actual), paired, 10k draws
                draws = []
                gi = {f: {g: [i for i in ids if L[i]['fam'] == f and L[i]['grp'] == g] for g in groups[f]} for f in fams}
                for _ in range(10000):
                    v = []
                    for f in fams:
                        gs = rng.choice(groups[f], size=len(groups[f]), replace=True)
                        fi = [i for g in gs for i in gi[f][g]]
                        v.append(100 * (np.log(np.mean([ts[i] for i in fi]) / np.mean([base[m][i] for i in fi]))
                                        - np.log(np.mean([act[i] for i in fi]) / np.mean([base[m][i] for i in fi]))))
                    draws.append(np.mean(v))
                rec[m]['tscale_minus_actual'] = dict(point=rec[m]['tscale'] - rec[m]['actual'],
                                                     lb95=float(np.percentile(draws, 5)), ub95=float(np.percentile(draws, 95)))
        res[name] = rec
        del S
        print(name, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items() if k in ('dlms_mean', 'dlms_rms')}),
              '| U act %+.2f tscale %+.2f var-only %+.2f' % (rec['U']['actual'], rec['U']['tscale'], rec['U']['var_only']),
              '| tscale-act %+.2f [%+.2f, %+.2f]' % tuple(rec['U']['tscale_minus_actual'][k] for k in ('point', 'lb95', 'ub95')),
              '| K %+.2f -> %+.2f | Kc %+.2f -> %+.2f' % (rec['K']['actual'], rec['K']['tscale'], rec['Kc']['actual'], rec['Kc']['tscale']),
              '| U by fam act', {f: round(v, 1) for f, v in rec['U']['actual_by_family'].items()},
              'tscale', {f: round(v, 1) for f, v in rec['U']['tscale_by_family'].items()},
              '| dl by fam', {f: round(v, 1) for f, v in rec['dlms_mean_by_family'].items()}, flush=True)
    Path(argv[1] if argc > 1 else 'cf_e024.json').write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
