"""python t3.py foot|road <first> <last> <conds>: the gate adviser's worlds (w.py, copied), two photos of one scene, new far set. Each photo has its own small error; the big one is shared."""
import os, sys
from w import *
import gate, json
kind, a, b, C = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(','); out = f'p_{kind}.jsonl'; I3 = np.eye(3); T0 = time.time()
for s in range(a, b):
    if os.path.exists(out) and any(json.loads(l)['seed'] == s for l in open(out)): continue
    if time.time()-T0 > 35: break
    g = np.random.default_rng(90000+s); amp = float(g.uniform(15, 60)); W = (760, 380)[s % 3 == 2] if kind == 'foot' else 816; r = row(W); mk = foot if kind == 'foot' else road; kw = dict(mm=45) if kind == 'foot' else {}; B, S, Cm, P, L, _ = mk(s, amp, **kw); _, _, C2, P2, _, _ = mk(s+5000, amp, **kw); o = {c: [] for c in C}; sg = g.choice([-1, 1], 3)
    for i, (R, c) in enumerate(Cm[:2]):
        _, im = photo(r, R, c, B, S, L); im = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_GRAY2BGR); X = cam(P if kind == 'foot' else P[i], R, c, r); X2 = cam(P2 if kind == 'foot' else P2[i], *C2[i], r)
        for k in C:
            d, q = g.normal(0, .025, 3), g.normal(0, .12, 3)
            if k in ('0',): d, q = 0*d, 0*q
            if k == 'mid': d, q = d*1.6, q*2
            if k[0] == '+': d = d+I3['sda'.index(k[1])]*sg['sda'.index(k[1])]*float(k[2:])/100
            y, n = gate.scores((Q.from_rotvec(np.radians(q)).apply(X2 if k == 'other' else X)+d).astype(np.float32), r, im); o[k].append([n, gate.answer(y), gate.answer(y, True)])
    open(out, 'a').write(json.dumps(dict(seed=s, o=o))+'\n'); print(kind, s, round(time.time()-T0), flush=True)
