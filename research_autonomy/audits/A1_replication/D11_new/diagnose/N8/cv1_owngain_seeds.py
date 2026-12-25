"""Diagnosis N8 (M758.w7): own-constant gain of each of CV1's eight models (cv1.table's gain = 100(1 - own_b/m_b), 95% percentile, 10,000 draws)
under the 20 seeds of CV1's edge check (20261223 + k, k = 0 is the registered run), with the source code (cv1.py, e28_without_diode[_2]).
Reports the upper end to 3 decimals and whether the interval excludes 0. Nothing written outside this folder."""
import importlib.util, json, os, sys
import numpy as np
CV = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A3_claims/followups/CV1'


def main(argc: int, *argv: str) -> int:
    K = int(argv[1]) if argc > 1 else 20
    models = argv[2].split(',') if argc > 2 else None
    spec = importlib.util.spec_from_file_location('cv1', f'{CV}/cv1.py'); cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)
    sys.path.insert(0, f'{cv.RA}/code/x12'); import e28_without_diode as D; import e28_without_diode_2 as D2
    P, ds, blk, pl, lost = D.read_public(); assert lost == 0
    sets = list(D.SEVEN); base = D.SEED; out = {}
    E = {r: P[r] for r in (models or cv.EIGHT)}
    for k in range(K):
        D.SEED = base+k
        row = {}
        for b in E:
            m = np.mean([D.means(np.abs(E[b])[:, None], ds, blk, sets=sets)[s][:cv.DRAWS+1, 0] for s in sets], 0)
            own, _ = D2.own_constant(E[b], ds, blk, sets, cv.DRAWS)
            g = cv.q(100*(1-own/m))
            row[cv.nm(b)] = g
        out[base+k] = row
        print(f'seed {base+k}: ' + '; '.join(f'{n} {g[0]:+.2f} [{g[1]:+.3f}, {g[2]:+.3f}]{" shown" if (g[1] > 0 or g[2] < 0) else ""}' for n, g in row.items()), flush=True)
    D.SEED = base
    print('\nper model, seeds whose 95% interval excludes 0 (shown), of', K)
    for n in out[base]:
        his = np.array([out[s][n][2] for s in out]); los = np.array([out[s][n][1] for s in out])
        shown = int(((los > 0) | (his < 0)).sum())
        print(f'  {n:15s} shown in {shown}/{K}; registered [{out[base][n][1]:+.3f}, {out[base][n][2]:+.3f}]; upper end mean {his.mean():+.3f} sd {his.std(ddof=1) if K > 1 else 0:.3f}; lower end mean {los.mean():+.3f}')
    json.dump({str(s): r for s, r in out.items()}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cv1_owngain_seeds_out.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
