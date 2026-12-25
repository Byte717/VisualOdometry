"""Reviewer: X22 records, identity only. Duplicates over all records, the 'last' field, place against the npz, ids against the npz.
usage: python x22_join.py <records.jsonl.gz> <npz>"""
import gzip, json, sys
from collections import Counter
import numpy as np

def main(argc, *argv):
    z = np.load(argv[2], allow_pickle=True)
    ds, pl, fn = (np.asarray(z[k]).astype(str) for k in ('ds', 'pl', 'fn'))
    place = {(a, b): c for a, b, c in zip(ds, fn, pl)}
    keys, last, badplace, notinnpz = Counter(), Counter(), Counter(), Counter()
    q = Counter()
    with gzip.open(argv[1], 'rt') as f:
        for line in f:
            r = json.loads(line)
            keys[(r['set'], r['id'], r['frame'], r['model'], r['cam'])] += 1
            last[repr(r.get('last'))[:40]] += 1
            q[type(r.get('q')).__name__] += 1
            k = (r['set'], r['id'])
            if k not in place:
                notinnpz[r['set']] += 1
            elif place[k] != r['place']:
                badplace[r['set']] += 1
    print('records', sum(keys.values()), 'distinct keys', len(keys), 'keys seen more than once', sum(v > 1 for v in keys.values()))
    print('last field values (first 10 kinds):', list(last.items())[:10])
    print('q field types:', dict(q))
    print('records whose (set,id) is not in the npz:', dict(notinnpz))
    print('records whose place differs from the npz place:', dict(badplace))
    W = Counter((k[0]) for k in keys if k[2] == 'W' and k[3] == 'moge2' and k[4] == 'U')
    print('W moge2 U photos per set:', dict(W))
    return 0

if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
