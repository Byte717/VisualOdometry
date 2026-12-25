"""L09 independent re-derivation of X22 point values (Table S7, 5.5 bullets) from the stored records. Own code, no import of judge/e28.
usage: python indep.py <RA root>"""
import glob
import json
import re
import sys
import numpy as np

SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
FIVE = ['moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2']
CONST = .0407


def main(argc, *argv):
    root = argv[1]
    z = np.load(f'{root}/results/dimed_errors/errors_44runs.npz')
    E, runs, ds, pl0, fn = z['E'], [str(r) for r in z['runs']], z['ds'].astype(str), z['pl'].astype(str), z['fn'].astype(str)
    print('photos', len(ds), 'nonfinite rows', int((~np.isfinite(E).all(1)).sum()))
    place = []
    for s, f, p in zip(ds, fn, pl0):
        if s == 'NYUv2': place.append('n' + str(int(re.findall(r'\d+', f)[-1]) // 8))
        elif s == 'DDAD': place.append('d' + str(int(f.split('/')[1]) // 80))
        else: place.append(p)
    place = np.array(place)
    print('places', {s: len(set(place[ds == s])) for s in SEVEN})
    pub = {(m, c): E[:, runs.index(m + ('_withK' if c == 'K' else ''))] for m in FIVE for c in 'UK'}
    # records
    R = {}
    dup = 0
    for p in sorted(glob.glob(f'{root}/results/x22/*.jsonl')):
        for line in open(p):
            r = json.loads(line); k = (r['model'], r['set'], r['id'], r['frame'], r['cam'])
            if k in R: dup += 1
            R[k] = r
    print('records', len(R), 'duplicates', dup)
    idx = {(s, f): j for j, (s, f) in enumerate(zip(ds, fn))}
    extra = [k for k in R if (k[1], k[2]) not in idx]
    print('records with a photo not in npz', len(extra))
    whole = {}
    for (m, c) in pub:
        v = pub[m, c].copy(); miss = 0; thin = 0
        for j, (s, f) in enumerate(zip(ds, fn)):
            if s == 'DIODE': continue
            r = R.get((m, s, f, 'W', c))
            if r is None or r['e'] is None: miss += 1; v[j] = np.nan; continue
            if r['n'] < .99 * r['n_truth']: thin += 1
            v[j] = r['e']
        whole[m, c] = v
        if miss or thin: print('MISSING', m, c, miss, thin)
    # count W lines per set per model/cam
    for m in FIVE:
        cnt = {s: sum(1 for k in R if k[0] == m and k[1] == s and k[3] == 'W' and k[4] == 'U') for s in SEVEN if s != 'DIODE'}
        print(m, 'W U lines per set', cnt)

    def setmean(x, s):
        k = ds == s; return np.mean([x[k & (place == g)].mean() for g in np.unique(place[k])])

    def err(x, sets): return np.mean([setmean(np.abs(x), s) for s in sets])

    def gain(a, b, sets): return 100 * (1 - err(a, sets) / err(b, sets))
    SIX = [s for s in SEVEN if s != 'DIODE']
    print('\nTable S7 point values: cut | whole | whole without DIODE | whole-cut')
    for c in 'KU':
        rows = [('const', None)] + [(m, None) for m in FIVE[1:]]
        if c == 'U': rows += [(m, 'const') for m in FIVE[1:]]
        for m, o in rows:
            out = []
            for src in (pub, whole):
                a = src['moge2', c] + CONST if m == 'const' else src[m, c]
                b = src['moge2', c] + CONST if o == 'const' else src['moge2', c]
                out.append((gain(a, b, SEVEN), gain(a, b, SIX)))
            print(f'  {c} {m} over {o or "moge2"}: {out[0][0]:.1f} | {out[1][0]:.1f} | {out[1][1]:.1f} | {out[1][0]-out[0][0]:.1f}')
    print('\nleave-one-out, whole')
    for name, drop in [('noHAMMER', ['HAMMER']), ('noKITTI', ['KITTI']), ('noDDAD', ['DDAD']), ('noETH3D', ['ETH3D']), ('noDDAD_iBims', ['DDAD', 'iBims-1'])]:
        S = [s for s in SEVEN if s not in drop]
        print(f'  {name}: const K {gain(whole["moge2","K"]+CONST, whole["moge2","K"], S):.1f} (cut {gain(pub["moge2","K"]+CONST, pub["moge2","K"], S):.1f}); MA/U {gain(whole["metricanything_pointmap","U"], whole["moge2","U"], S):.1f}; MA/U+ {gain(whole["metricanything_pointmap","U"], whole["moge2","U"]+CONST, S):.1f}; FG/U {gain(whole["foundationgeo","U"], whole["moge2","U"], S):.1f}; UK/U {gain(whole["unik3d","U"], whole["moge2","U"], S):.1f}; UK/K {gain(whole["unik3d","K"], whole["moge2","K"], S):.1f}; UD/U change {gain(whole["unidepth_v2","U"], whole["moge2","U"], S)-gain(pub["unidepth_v2","U"], pub["moge2","U"], S):.1f}')
    print('\nset by set, constant K whole:', {s: round(gain(whole['moge2', 'K'] + CONST, whole['moge2', 'K'], [s]), 1) for s in SEVEN})
    print('set by set, constant U whole:', {s: round(gain(whole['moge2', 'U'] + CONST, whole['moge2', 'U'], [s]), 1) for s in SEVEN})
    print('set by set, constant U cut:', {s: round(gain(pub['moge2', 'U'] + CONST, pub['moge2', 'U'], [s]), 1) for s in SEVEN})
    print('size errors moge2 U cut/whole', round(err(pub['moge2', 'U'], SEVEN), 3), round(err(whole['moge2', 'U'], SEVEN), 3), 'K', round(err(pub['moge2', 'K'], SEVEN), 3), round(err(whole['moge2', 'K'], SEVEN), 3))
    print('KITTI moge2 U cut/whole', round(err(pub['moge2', 'U'], ['KITTI']), 3), round(err(whole['moge2', 'U'], ['KITTI']), 3), 'K', round(err(pub['moge2', 'K'], ['KITTI']), 3), round(err(whole['moge2', 'K'], ['KITTI']), 3))
    print('MA U err cut/whole', round(err(pub['metricanything_pointmap', 'U'], SEVEN), 3), round(err(whole['metricanything_pointmap', 'U'], SEVEN), 3))
    np.savez('/private/tmp/claude-501/s/696709316433/scratchpad/l09_whole.npz', **{f'{m}|{c}': v for (m, c), v in whole.items()}, place=place, ds=ds, fn=fn)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
