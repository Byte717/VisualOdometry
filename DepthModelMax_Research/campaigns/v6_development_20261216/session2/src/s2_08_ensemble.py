"""V6S2-08 complementary foundations: ViT-L, FoundationGeo, untrained geometric-mean ensemble, V6 head per foundation (+ fusing the corrected depths), V6 head on the fused
base depth, fixed shrinkage of that correction (alpha 0.25/0.5/0.75). Protocols: in-distribution (train bucket -> dev bucket, all families) and leave-one-family-out.
Usage: s2_08_ensemble.py regime=U seeds=3 [strategy=R0] [spec=C]  -> per (protocol, seed, variant, family) mean AbsRel and complementarity statistics."""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *


def main(argc, *argv):
    import pandas as pd
    o = dict(a.split('=', 1) for a in argv[1:argc])
    regime, seeds, strat, spec = o.get('regime', 'U'), int(o.get('seeds', 3)), o.get('strategy', 'R0'), o.get('spec', 'C')
    WF = make_world('fused:A.vitl+foundationgeo', regime)
    WL, WG = WF.Wa, WF.Wb
    rows, t0 = [], time.time()
    folds = [('indist', (WF.co.bucket == 'train'), (WF.co.bucket == 'dev'))]
    for fam in np.unique(WF.fam):
        tm, em = WF.lofo_masks(fam)
        folds.append((f'lofo:{fam}', tm, em))
    for name, tm, em in folds:
        if em.sum() < 8:
            continue
        for sd in range(seeds):
            yL, _ = WL.fold(tm, spec=spec, strategy=strat, seed=sd)
            yG, _ = WG.fold(tm, spec=spec, strategy=strat, seed=sd)
            yF, _ = WF.fold(tm, spec=spec, strategy=strat, seed=sd)
            V = {'ViT-L raw': WL.base, 'FoundationGeo raw': WG.base, 'ensemble raw': WF.base, 'ViT-L + V6': WL.ar(yL), 'FoundationGeo + V6': WG.ar(yG),
                 'ensemble of corrected members': WF.ar(0.5 * (yL + yG)), 'V6 on fused ensemble': WF.ar(yF),
                 'ensemble raw + 0.25*V6': WF.ar(0.25 * yF), 'ensemble raw + 0.5*V6': WF.ar(0.5 * yF), 'ensemble raw + 0.75*V6': WF.ar(0.75 * yF),
                 'ensemble oracle scale': WF.oracle}
            m = em & WF.ok & WL.ok & WG.ok
            for fam in np.unique(WF.fam[m]):
                s = m & (WF.fam == fam)
                grp = len(np.unique(WF.gkey[s]))
                comp = np.corrcoef(WL.ystar[s], WG.ystar[s])[0, 1] if s.sum() > 5 else np.nan
                for vn, ar in V.items():
                    rows.append({'protocol': name, 'seed': sd, 'family': fam, 'variant': vn, 'n_views': int(s.sum()), 'n_groups': grp, 'absrel': float(ar[s].mean()),
                                 'corr_ystar_L_FG': float(comp), 'frac_ens_better_than_best_member_raw': float(np.mean(WF.base[s] < np.minimum(WL.base[s], WG.base[s])))})
            print(name, sd, f'{time.time() - t0:.0f}s', flush=True)
    out = C.CAMPAIGN / 'session2' / 'experiments' / f'V6S2-08_ensemble_{regime}_{strat}_{spec}'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'ensemble_rows.csv', index=False)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
