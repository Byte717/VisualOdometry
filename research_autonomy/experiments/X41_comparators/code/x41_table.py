"""X41 tables (RULES.md section 4): absolute marks per model (per set, six-set mean with its interval), gains over moge2_vitb and over const, the same-size pairs,
the X-camera control and the parity check (section 3). Counting is research_autonomy/code/nextgen/judge.py (imported; its sha256 is checked). No model is run.
usage: python x41_table.py <x41 records (dir or .jsonl[.gz]; several joined by commas)> <parity records (dir or file)> <out.json> [<MoGe-3 photo list.json>]"""
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.abspath(f'{HERE}/../../..'); NG = f'{RA}/code/nextgen'
JUDGE_SHA = '3030acf2969cd42dc21a43eb1f7a4c7c09b27ece28378218af781dcf34976251'
SAME = ['moge2_vits', 'moge2_vitb', 'unik3d_s', 'unik3d_b', 'unidepth_v2_s', 'unidepth_v2_b']; MARKS = ['e', 'rel', 'd1']; PARITY = ('moge2', 'unik3d')


def main(argc: int, *argv: str) -> int:
    if argc < 4: print(__doc__); return 2
    assert hashlib.sha256(open(f'{NG}/judge.py', 'rb').read()).hexdigest() == JUDGE_SHA, 'judge.py is not the one of 191fba2f'
    sys.path.insert(0, NG); import judge as J
    D = J.D; SIX = [s for s in D.SEVEN if s != 'DIODE']
    R = J.read([f'{RA}/results/x22/records.jsonl.gz', f'{RA}/results/x36/records.jsonl.gz', *argv[1].split(',')]); R = {k: v for k, v in R.items() if k[0] != 'moge2_normal'}
    sub = None if argc < 5 else {(s, i) for s, v in json.load(open(argv[4])).items() for i, _ in v}
    models = sorted({k[0] for k in R}); out = dict(models=models, absolute={}, over_vitb={}, over_const={}, same_size_pairs={}, control_x={}, parity={}, moge3_pairs={}, moge3_photos=None if sub is None else len(sub))

    def absolute(T, m, metric):
        x = T.col(m, metric); k = np.isfinite(x)
        if not k.any(): return None
        cov = {s: float(k[T.ds == s].mean()) for s in T.sets}; sets = [s for s in T.sets if k[T.ds == s].any()]; M = J.means(x[k][:, None], T.ds[k], T.pl[k], sets)
        miss, lost = {}, {}
        for (s, i) in T.ph:
            r = T.rec('moge2' if m == 'const' else m, s, i)
            if r is None: miss[s] = miss.get(s, 0)+1
            elif J.J.value(r) is None: lost[s] = lost.get(s, 0)+1
        o = dict(by_set={s: J.ci(M[s][:, 0]) for s in sets}, coverage=cov, photos=int(k.sum()), missing=miss, lost=lost)
        if sets == SIX: o['mean6'] = J.ci(D.mean(M, SIX)[:, 0])
        return o

    def pairs(T, tag, ms):
        for m in ms:
            for metric in MARKS:
                if m != 'moge2_vitb' and f'{T.cam}/{metric}/{m}{tag}' in out['absolute'] and f'{T.cam}/{metric}/moge2_vitb{tag}' in out['absolute']:
                    out['over_vitb'][f'{T.cam}/{metric}/{m}{tag}'] = J.mark(T, m, 'moge2_vitb', metric, False)
            if f'{T.cam}/e/{m}{tag}' in out['absolute'] and m not in ('moge2', 'const'):
                out['over_const'][f'{T.cam}/e/{m}{tag}'] = J.mark(T, m, 'const', 'e', False)

    for cam in ('U', 'K'):
        T = J.Table(R, 'W', 'top', cam, SIX); full = [m for m in models if m != 'moge3' or sub is None]                # MoGe-3 on a subset only if a list is given (RULES section 7: all photos)
        for m in full+['const']:
            for metric in MARKS:
                a = absolute(T, m, metric)
                if a: out['absolute'][f'{cam}/{metric}/{m}'] = a
        pairs(T, '', full+['const'])
        for metric in MARKS:
            for a in SAME:
                for b in SAME:
                    if a != b and f'{cam}/{metric}/{a}' in out['absolute'] and f'{cam}/{metric}/{b}' in out['absolute']:
                        out['same_size_pairs'][f'{cam}/{metric}/{a}/{b}'] = J.mark(T, a, b, metric, False)
        for metric in MARKS:                                                # MoGe-3 against MoGe-2 L and each same-size model (RULES section 8)
            for b in ['moge2']+SAME:
                if sub is None and f'{cam}/{metric}/moge3' in out['absolute'] and f'{cam}/{metric}/{b}' in out['absolute']:
                    out['moge3_pairs'][f'{cam}/{metric}/{b}'] = J.mark(T, 'moge3', b, metric, False)
        if sub is not None and 'moge3' in models:                          # every model on MoGe-3's photos only (RULES section 4)
            Ts = J.Table({k: v for k, v in R.items() if (k[1], k[2]) in sub}, 'W', 'top', cam, SIX)
            for m in models+['const']:
                for metric in MARKS:
                    a = absolute(Ts, m, metric)
                    if a: out['absolute'][f'{cam}/{metric}/{m}@moge3'] = a
            pairs(Ts, '@moge3', models+['const'])
    for m in models:                                                     # X camera: e_X - e_K on the photos with both
        d = []
        for (mm, s, i, f, l, c), r in R.items():
            q = R.get((m, s, i, 'W', 'top', 'K'))
            if mm == m and f == 'W' and l == 'top' and c == 'X' and r['e'] is not None and q is not None and q['e'] is not None: d.append(r['e']-q['e'])
        if d: d = np.array(d); out['control_x'][m] = dict(n=len(d), median=float(np.median(d)), q10=float(np.quantile(d, .1)), q90=float(np.quantile(d, .9)), max_from_ln11=float(np.abs(d-math.log(1.1)).max()))
    P = J.read([argv[2]])
    for m in PARITY:
        dif, dn, nt = [], [], 0
        for (mm, s, i, f, l, c), r in P.items():
            q = R.get((m, s, i, f, 'top', c))
            if mm != m or f != 'W' or c not in ('U', 'K') or q is None or r['e'] is None or q['e'] is None: continue
            dif.append(abs(r['e']-q['e'])); dn.append(abs(r['n']-q['n'])/q['n_truth']); nt += r['n_truth'] == q['n_truth']
        ok = len(dif) == 40 and nt == 40 and max(dn) <= .001 and float(np.median(dif)) <= .001 and float(np.max(dif)) <= .005
        out['parity'][m] = dict(values=len(dif), n_truth_equal=nt, max_dn=float(max(dn)) if dn else None, median=float(np.median(dif)) if dif else None, max=float(np.max(dif)) if dif else None, holds=bool(ok))
    json.dump(out, open(argv[3], 'w'), indent=1, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))
    print('parity', out['parity']); print('control X', {m: (round(v['median'], 4), round(v['max_from_ln11'], 4)) for m, v in out['control_x'].items()}); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
