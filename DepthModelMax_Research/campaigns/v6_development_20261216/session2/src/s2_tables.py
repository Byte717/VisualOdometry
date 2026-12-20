"""Summarise lofo_rows.csv files: per (spec, strategy) seed-mean/sd of the aggregate over adequate families (>=20 groups), improved fraction, worst family, constant comparator,
plus per-family table. Usage: s2_tables.py DIR... > markdown"""
import sys
import numpy as np
import pandas as pd


def md(df, index=False):
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in d.iterrows():
        out.append('| ' + ' | '.join('' if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + ' |')
    return '\n'.join(out)


def agg(df):
    ad = df[df.n_groups >= 20]
    out = {}
    if len(ad) == 0:
        return out
    out['rel_agg'] = np.exp(np.log1p(ad.rel).mean()) - 1
    out['const_agg'] = np.exp(np.log1p(ad.const_rel).mean()) - 1
    out['frac_impr'] = (ad.rel < 0).mean()
    out['worst'] = ad.rel.max(); out['worst_fam'] = ad.loc[ad.rel.idxmax(), 'held_out_family']
    out['n_fam'] = len(ad); out['n_gt5'] = int((ad.rel > 0.05).sum())
    out['rel_all_units'] = np.exp(np.log1p(df.rel).mean()) - 1
    return out


def main(dirs):
    for d in dirs:
        df = pd.read_csv(f'{d}/lofo_rows.csv')
        print(f'\n### {d.split("/")[-1]}\n')
        rows = []
        for (spec, strat), g in df.groupby(['spec', 'strategy']):
            per = [agg(gs) for _, gs in g.groupby('seed')]
            per = [p for p in per if p]
            if not per:
                continue
            m = lambda k: np.mean([p[k] for p in per]); s = lambda k: np.std([p[k] for p in per])
            rows.append({'spec': spec, 'strategy': strat, 'agg_rel_%': f'{100*m("rel_agg"):+.1f} ± {100*s("rel_agg"):.1f}', 'const_%': f'{100*m("const_agg"):+.1f}',
                         'frac_fams_improved': f'{m("frac_impr"):.2f}', 'worst_fam_rel_%': f'{100*m("worst"):+.1f} ({per[0]["worst_fam"]})', 'n_fam_regress>5%': f'{m("n_gt5"):.1f}/{per[0]["n_fam"]}',
                         'all_units_agg_%': f'{100*m("rel_all_units"):+.1f}', 'seeds': len(per)})
        print(md(pd.DataFrame(rows)))
        piv = df.groupby(['spec', 'strategy', 'held_out_family']).rel.mean().unstack(2) * 100
        print('\nper-family mean rel change % (seed mean):\n')
        print(md(piv.round(1), index=True))


if __name__ == '__main__':
    main(sys.argv[1:])
