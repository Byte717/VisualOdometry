"""Made-up records for judge.py, built from the published errors plus planted changes. No model, no photo.
usage: python code/x22/test_judge.py <empty folder> [names of cases]"""
import contextlib
import io
import json
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge as J


def write(folder, P, ds, pl, fn, x17, change=lambda m, c, s: 0., cut=0., x=.07, lose=0, skip=(), thin=False, lose_ibims=0, unrun=0):
    os.makedirs(folder); r = np.random.default_rng(0); idx = {s: np.flatnonzero(ds == s) for s in J.SIX}
    for m in J.FIVE:
        if m in skip: continue
        with open(f'{folder}/{m}_1.jsonl', 'w') as a, open(f'{folder}/{m}_2.jsonl', 'w') as b:
            for s in J.SIX:
                for k, i in enumerate(idx[s]):
                    f = a if s == 'KITTI' or k % 20 == 0 else b; base = dict(set=s, id=fn[i], place=pl[i], model=m, tokens=3600, n_truth=1000, n=1000); rows = []
                    for c in 'UK':
                        e = P[m+J.KEY[c]][i]; w = e+change(m, c, s); gone = m == 'unik3d' and (s == 'DDAD' and k < lose or s == 'iBims-1' and k < lose_ibims); rows.append(base | dict(frame='W', cam=c, e=None if gone else w, e_in=None if gone else w) | (dict(n=3) if thin and m == 'unik3d' else {}))
                        if k % 20 == 0: rows.append(base | dict(frame='L', cam=c, e=e+cut*(m == 'foundationgeo')+r.normal(0, .0003)))
                        if s == 'KITTI' and m in ('unik3d', 'unidepth_v2'): rows.append(base | dict(frame='R', cam=c, e=w+.01))
                    if k % 20 == 0: rows.append(base | dict(frame='W', cam='X', e=P[m+'_withK'][i]+change(m, 'K', s)+x))
                    if not (m == 'unik3d' and s == 'HAMMER' and k >= len(idx[s])-unrun): f.write(''.join(json.dumps(q)+'\n' for q in rows))
    with open(f'{folder}/moge2_normal_1.jsonl', 'w') as f:
        for q in map(json.loads, open(x17)):
            if q['setting'] == 'W36' and q['cam'] in 'UK': f.write(json.dumps(dict(set='KITTI', id=q['id'], place='', model='moge2_normal', tokens=3600, frame='W', cam=q['cam'], e=q['new'], n_truth=1, n=1))+'\n')


def first(folder):
    """A copy with the files of the first stage only."""
    os.makedirs(folder+'_1'); [open(f'{folder}_1/{f}', 'w').write(open(f'{folder}/{f}').read()) for f in os.listdir(folder) if f.endswith('_1.jsonl')]; return folder+'_1'


def main(argc: int, *argv: str) -> int:
    P, ds, pl, *_ = J.D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); x17 = f'{J.ROOT}/results/x17/records.jsonl'; ok = True
    cases = dict(same=({}, ['constant with the true camera: harm holds -15.3', 'metricanything_pointmap, no camera, over MoGe-2: ahead 20.6', 'over MoGe-2 plus the constant: ahead 13.8', 'unidepth_v2, no camera, over MoGe-2: behind -11.9', 'true camera: none; six sets really run: none; without DDAD and iBims-1: none', 'six sets really run: not shown']),
        constant=(dict(change=lambda m, c, s: -.12 if m == 'moge2' and c == 'K' else 0), ['constant with the true camera: turns to help']), far_sets=(dict(change=lambda m, c, s: -.45 if m == 'moge2' and c == 'K' and s in ('DDAD', 'iBims-1') else 0), ['hangs on DDAD and iBims-1']),
        lead=(dict(change=lambda m, c, s: .2 if m == 'metricanything_pointmap' and c == 'U' else 0), ['metricanything_pointmap, no camera, over MoGe-2: behind']), cut=(dict(cut=.02), ['A CONTROL FAILS']), camera=(dict(x=0.), ['A CONTROL FAILS']), lost_few=(dict(lose=5), ['photos lost 5 of 3554', 'harm holds']), kitti=(dict(change=lambda m, c, s: -.083 if m == 'moge2' and c == 'K' and s == 'KITTI' else 0), ['harm holds', 'KITTI HELPS']), thin=(dict(thin=True), ['A CONTROL FAILS']), one_early=(dict(lose_ibims=1), ['photos lost 1 of 3554', 'harm holds']), cut_short=(dict(unrun=7), ['14 lines missing', 'A CONTROL FAILS']), step=(dict(change=lambda m, c, s: .03 if m == 'moge2' and c == 'U' else 0), ['over MoGe-2: -4.1 [', 'over MoGe-2 plus the constant: 0.1 [']), lost_many=(dict(lose=40), ['A CONTROL FAILS']), missing=(dict(skip=('unik3d',)), ['A CONTROL FAILS']))
    if argc > 2: cases = {k: v for k, v in cases.items() if k in argv[2:]}
    for name, (kw, want) in cases.items():
        d = f'{argv[1]}/{name}'; write(d, P, ds, pl, fn, x17, **kw); b = io.StringIO()
        with contextlib.redirect_stdout(b): J.main(3, 'judge.py', d, x17)
        t = b.getvalue(); good = all(w in t for w in want); ok &= good; print('ok ' if good else 'BAD', name)
        if not good or name == 'same': print(t[-2500:] if not good else t[t.index('VERDICTS'):])
    if 'same' not in cases: return 0 if ok else 1
    b = io.StringIO()
    with contextlib.redirect_stdout(b): z = J.main(4, 'judge.py', '--controls', first(f'{argv[1]}/same'), x17)
    print('ok ' if z == 0 else 'BAD', 'controls only'); return 0 if ok and z == 0 else 1


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
