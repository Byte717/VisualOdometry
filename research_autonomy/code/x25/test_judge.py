"""Made-up records for code/x25/judge.py: published errors and X22's lines plus planted changes. No model, no photo.
usage: python code/x25/test_judge.py <empty folder> [names of cases]"""
import contextlib
import io
import json
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
_s = importlib.util.spec_from_file_location('x25_judge', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'judge.py')); Q = importlib.util.module_from_spec(_s); _s.loader.exec_module(Q); D, J = Q.D, Q.J


def write(folder, P, ds, pl, fn, W, change=lambda m, c, s, w: 0., cut=0., whole=0., tokens=1200, lose=0, unrun=0, still=False, scale=lambda m, c, w: 1., diode=0.):
    os.makedirs(folder); r = np.random.default_rng(0)
    for m in Q.FIVE:
        with open(f'{folder}/{m}_0.jsonl', 'w') as f:
            for s in D.SEVEN:
                for k, i in enumerate(np.flatnonzero(ds == s)):
                    if m == 'unik3d' and s == 'HAMMER' and k < unrun: continue
                    for l in ['low']+['mid']*(k % 4 == 0)+['top']*(k % 20 == 0):
                        for w in ('W' if s == 'DIODE' else 'WL'):
                            for c in 'UK'+'J'*(s == 'DIODE'):
                                base = P[m+J.KEY[c.replace('J', 'K')]][i]+.005*(c == 'J') if w == 'L' or s == 'DIODE' else W[m, s, fn[i], 'W', 'top', c]['e']; e = base+{'low': (scale(m, c, w)-1)*base+change(m, c, s, w)+(0 if still else .004*(-1)**k), 'mid': .01, 'top': (diode if s == 'DIODE' else cut if w == 'L' else whole)+r.normal(0, .0001)}[l]
                                n = dict(low=tokens, mid=1800, top=3600)[l] if m in Q.ONCE else Q.LEVEL[l]; f.write(json.dumps(dict(set=s, id=fn[i], place=pl[i], model=m, frame=w, level=l, cam=c, tokens=n, e=None if m == 'unik3d' and s == 'KITTI' and l == 'low' and k < lose else e, n=10, n_truth=10))+'\n')


def main(argc: int, *argv: str) -> int:
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{Q.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); W = {k: r for k, r in Q.read([f'{Q.ROOT}/results/x22/records.jsonl.gz']).items() if k[3] == 'W' and k[5] in 'UK'}; ok = True
    cases = dict(same=({}, 0, ['all sets run, places as in Table 5', 'DIODE by its 6 scenes', 'U  foundationgeo: 11.2 [-1', 'Firm 0: none', 'Sentence: words change on the border', 'Sentence: no verdict changes', 'moge2 +0.0050', 'K  const: -15.3', 'U  metricanything_pointmap: 20.6', 'U+ metricanything_pointmap: 13.8', 'K  const: -6.7', 'U  metricanything_pointmap: 14.9', 'turned round (ahead to behind or back): 0'], [' 5 of 17', ' 6 of 17']),
        near=(dict(change=lambda m, c, s, w: -.12 if m == 'moge2' and c == 'K' else 0), 0, ['behind -> ahead | same words with other seeds 20, 20 of 20 CHANGES, and the change is shown', 'K  const behind -> ahead', 'words steady', 'Sentence: the tokens change verdicts'], ['Firm 0']),
        whole_only=(dict(change=lambda m, c, s, w: -.12 if m == 'moge2' and c == 'K' and w == 'W' and s != 'DIODE' else 0), 0, ['of 20 CHANGES, and the change is shown', 'K  const: -15.3 [-19.6, -11.7] | -15.'], []),
        border=(dict(scale=lambda m, c, w: .985 if m == 'unik3d' and c == 'U' and w == 'W' else 1.), 0, ['not shown -> ahead', 'and the change is shown, a word ON THE BORDER of the seeds', 'Firm 0', 'Sentence: words change on the border'], ['Sentence: the tokens']),
        diode_only=(dict(diode=.02), 0, ['A CONTROL FAILS WITH DIODE', 'CONTROLS without DIODE', 'over the six sets', 'K  const: -17.2'], ['FAILS: no verdict', 'DIODE by its']),
        start_differs=(dict(change=lambda m, c, s, w: .3 if m == 'foundationgeo' and c == 'U' and w == 'L' else 0), 0, ['U  foundationgeo ahead (not shown by scenes) -> behind', 'Sentence: the tokens change verdicts', 'Sentence: words change on the border'], []),
        t1=(dict(cut=.003), 1, ['T1 most tokens, cut photos, against the published errors: moge2 U', 'FAILS', 'no verdict'], ['===']), t2=(dict(whole=.002), 1, ['FAILS', 'no verdict'], ['===']), tokens=(dict(tokens=1800), 1, ['T3 moge2 tokens as asked', 'FAILS'], ['===']), still=(dict(still=True), 1, ['FAILS'], ['===']),
        few_lost=(dict(lose=6), 0, ['photos lost 6 of 4325'], ['FAILS']), many_lost=(dict(lose=8), 1, ['photos lost 8 of 4325', 'FAILS'], ['===']), unrun=(dict(unrun=1), 1, ['T4 all photos run', 'FAILS'], ['===']))
    for name, (kw, code, want, never) in cases.items():
        if argc > 2 and name not in argv[2:]: continue
        write(f'{argv[1]}/{name}', P, ds, pl, fn, W, **kw); o = io.StringIO()
        with contextlib.redirect_stdout(o): got = Q.main(2, 'judge.py', f'{argv[1]}/{name}')
        t = o.getvalue(); open(f'{argv[1]}/{name}.txt', 'w').write(t); bad = [x for x in want if x not in t]+['there: '+x for x in never if x in t]+([f'exit {got}'] if got != code else []); ok &= not bad; print(name, 'right' if not bad else f'WRONG {bad}', flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
