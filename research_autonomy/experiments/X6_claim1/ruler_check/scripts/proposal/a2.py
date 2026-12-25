import json, os, sys, numpy as np
for w in ('foot', 'road'):
    if not os.path.exists(f'g_{w}.jsonl'): continue
    R = [json.loads(l) for l in open(f'g_{w}.jsonl')]; print(w, 'scenes', len(R), 'outlines', int(np.median([q['o']['right'][0] for q in R])))
    for n in R[0]['o']:
        A = [q['o'][n] for q in R]; y = [a[1] is not None and all(a[1]) for a in A]; print(f"  {n:12s} yes {sum(y):2d} of {len(A)} | peak {sum(a[1] is not None and a[1][1] for a in A):2d} | not asked {sum(a[1] is None for a in A)}", {k: sum(b for b, q in zip(y, R) if q['kind'] == k) for k in sorted({q['kind'] for q in R})} if w == 'foot' else '')
