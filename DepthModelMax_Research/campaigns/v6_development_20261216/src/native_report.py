"""Native vs matched on the same 100-image subset (first 20 per domain of the exposed cohort). Writes report_tables/t1d_native_vs_matched.md."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    from depthModelMax.v6 import campaign as C
    from v601_report import load, composite, DOMS
    from build_tables import md
    df = load(C.CAMPAIGN / 'experiments' / 'V601_gateA')
    nat = df[(df.protocol == 'native')]
    keys = set(zip(nat.domain, nat['index']))
    d = df[(~df.failed) & df.solver.isin(['lm', 'None'])]
    d = d[[(a, b) in keys for a, b in zip(d.domain, d['index'])]]
    rows = []
    for (proto, model, cam), g in d.groupby(['protocol', 'model', 'camera']):
        if g.domain.nunique() < 5:
            continue
        rows.append({'protocol': proto, 'model': model, 'camera': cam, 'n_images': len(g), 'raw': composite(g, 'abs_rel'), 'median_aligned': composite(g, 'absrel_median_aligned'),
                     'best_scalar': composite(g, 'absrel_scale'), 'scale_shift': composite(g, 'absrel_scale_shift'), 'forward_s_mean': g.forward_s.mean(), 'failed_images': int(len(df[(df.protocol == proto) & (df.model == model) & (df.camera == cam) & df.failed]))})
    T = pd.DataFrame(rows)
    (C.CAMPAIGN / 'report_tables' / 't1d_native_vs_matched.md').write_text(md(T.round(4)))
    T.to_csv(C.CAMPAIGN / 'experiments' / 'V601_gateA' / 'native_vs_matched.csv', index=False)
    print(T.round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
