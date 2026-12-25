"""Diagnosis N8 (M758.w8): CV1's description row "largest runs" (cv1.LARGEST: Depth Pro 2 H+, MoGe-3 g in place of the L and default runs),
with the source code (cv1.table), registered seed and further seeds 20261223 + k. Lists, per seed, every lead shown raw that is no longer shown
over b plus its constant, with its point value (absorbed = point <= 6.85, CV1 RULES), and leads whose raw lower end lies within 1 point of 0.
Nothing written outside this folder."""
import importlib.util, json, os, sys
import numpy as np
CV = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A3_claims/followups/CV1'


def main(argc: int, *argv: str) -> int:
    K = int(argv[1]) if argc > 1 else 20
    spec = importlib.util.spec_from_file_location('cv1', f'{CV}/cv1.py'); cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)
    sys.path.insert(0, f'{cv.RA}/code/x12'); import e28_without_diode as D; import e28_without_diode_2 as D2
    P, ds, blk, pl, lost = D.read_public(); assert lost == 0
    sets = list(D.SEVEN); base = D.SEED; out = {}
    E = {r: P[r] for r in cv.LARGEST}
    for k in range(K):
        D.SEED = base+k
        res, _, _ = cv.table(E, ds, blk, sets, D, D2.own_constant, out=lambda *_: None)
        absorbed = [(cv.nm(r), cv.nm(b), res[b]['con'][r]) for b in res for r in res[b]['absorbed']]
        lostl = [(cv.nm(r), cv.nm(b), res[b]['con'][r]) for b in res for r in res[b]['lost']]
        le685 = [(cv.nm(r), cv.nm(b), res[b]['con'][r]) for b in res for r in res[b]['shown'] if res[b]['con'][r][0] <= 6.85]
        le509 = [(cv.nm(r), cv.nm(b), res[b]['con'][r]) for b in res for r in res[b]['shown'] if res[b]['con'][r][0] <= 5.09]
        fg = res['moge3_vitg']['raw'].get('foundationgeo'); fgc = res['moge3_vitg']['con'].get('foundationgeo')
        out[base+k] = dict(absorbed=absorbed, lost=lostl, shown_le_685=le685, shown_le_509=le509, n_shown=sum(len(res[b]['shown']) for b in res),
                           fg_over_moge3g_raw=fg, fg_over_moge3g_plus_c=fgc, gain_moge3g=res['moge3_vitg']['gain'])
        f = lambda L: '; '.join(f'{a} over {b} {c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]' for a, b, c in L) or 'none'
        print(f'seed {base+k}: shown leads {out[base+k]["n_shown"]}; absorbed (lost, point <= 6.85): {f(absorbed)} | lost: {f(lostl)} | '
              f'FoundationGeo over MoGe-3 g raw {fg[0]:+.2f} [{fg[1]:+.3f}, {fg[2]:+.2f}], plus c {fgc[0]:+.2f} [{fgc[1]:+.2f}, {fgc[2]:+.2f}]', flush=True)
    D.SEED = base
    n1 = sum(len(v['absorbed']) == 1 for v in out.values())
    print(f'\nseeds with exactly one absorbed lead (CV1 basis): {n1} of {K}; counts per seed: {[len(v["absorbed"]) for v in out.values()]}')
    print(f'seeds where FoundationGeo is shown ahead of MoGe-3 g raw: {sum(v["fg_over_moge3g_raw"][1] > 0 for v in out.values())} of {K}')
    json.dump({str(s): v for s, v in out.items()}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cv1_largest_seeds_out.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
