"""Reviewer: X22's place field against the place rule of code/x12/e28_without_diode.py (NYUv2: last number // 8; DDAD: scene // 80; else npz place).
usage: python x22_place_rule.py <records.jsonl.gz> <npz>"""
import gzip, json, re, sys
from collections import Counter
import numpy as np

def main(argc, *argv):
    z = np.load(argv[2], allow_pickle=True)
    ds, pl, fn = (np.asarray(z[k]).astype(str) for k in ('ds', 'pl', 'fn'))
    rule = {(s, f): (str(int(re.findall(r'\d+', f)[-1])//8) if s == 'NYUv2' else str(int(f.split('/')[1])//80) if s == 'DDAD' else p)
            for s, f, p in zip(ds, fn, pl)}
    bad, n = Counter(), Counter()
    with gzip.open(argv[1], 'rt') as f:
        for line in f:
            r = json.loads(line); n[r['set']] += 1
            if rule[(r['set'], r['id'])] != r['place']:
                bad[r['set']] += 1
    print('records per set', dict(n)); print('place differs from the e28 rule:', dict(bad) or 'none')
    return 0

if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
