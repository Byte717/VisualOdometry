"""Review round 2: compare the builder's r1 rows (13 x 64, 11 x 32, 7 x 64 and mlp32 planted fresh) with the
round-1 reviewer's independent rows (verify/T2_r1/rerun_extra*_s*.jsonl), field by field. Read-only.
Usage: cd verify/T2_r2 && ~/.venvs/orin/bin/python cross_r1.py > cross_r1.log"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def main(argc: int, *argv: str) -> int:
    rv = [json.loads(l) for p in glob.glob(os.path.join(ROOT, 'verify', 'T2_r1', 'rerun_extra*_s*.jsonl'))
          for l in open(p) if l.strip()]
    b = [json.loads(l) for p in glob.glob(os.path.join(ROOT, 'results', 't2_*.jsonl')) for l in open(p) if l.strip()]
    b = [r for r in b if r.get('code') == 'a9fb252814f7e06d' and 'phase' in r]
    n = same = 0
    for r in b:
        if r['arm'] == 'loop':
            continue
        cand = [x for x in rv if x['task'] == r['task'] and x['depth'] == r['depth'] and x['width'] == r['width']
                and x['seed'] == r['seed'] and x['lr'] == r['lr'] and x['steps'] == r['steps']
                and x.get('run_steps') == r.get('run_steps')]
        if len(cand) != 1:
            continue
        x = cand[0]
        n += 1
        f = ('val', 'train', 'test', 'diverged', 'diverged_step', 'params', 'macs')
        ok = all(x.get(k) == r.get(k) for k in f)
        same += ok
        if not ok:
            print('DIFF', r['phase'], r['task'], r['arm'], r['seed'], [(k, x.get(k), r.get(k)) for k in f])
    print(f'builder r1 control rows with a round-1 reviewer counterpart: {n}; identical: {same}')
    print('EXIT=0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
