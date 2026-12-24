"""Old gate scoring again with the new shared code, on the stored maps, into a temporary folder. Compares line by line with the stored files. Usage: guard_reg.py <gate1|gate2|shapes> <name> <code dir>"""
import json, os, sys, tempfile, time
import numpy as np
k, n, code = sys.argv[1:4]; sys.path.insert(0, code); V = f"/common/users/{os.environ['USER']}/vo"; t0 = time.time()
if k == 'shapes':
    import depth_guard; R = [json.loads(x) for x in open(f'{V}/data/r4/B/full/index.jsonl')]; c = 0
    for r in R:
        hw = np.load(f"{V}/data/r4/B/full/{r['npz']}")['rgb'].shape[:2]
        for m in ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d'): depth_guard.require_saved(np.load(f"{V}/results/r4/B_members/maps/{m}_U/{r['id'].replace('/', '__')}.npy").astype(np.float32), hw, m, r['id']); c += 1
    print('shapes', c, 'saved maps of Block B pass,', len(R), 'photos,', round(time.time()-t0), 's'); sys.exit()
import arms
P = {'zedd': f'{V}/data/g1/zedd', 'rellis': f'{V}/data/g1/rellis', 'fiord': f'{V}/data/g1/fiord'}.get(n, f'{V}/data/g2/{n}'); S = f'{V}/results/{"g1" if k == "gate1" else "g2"}/{n}'; T = tempfile.mkdtemp()
for f in os.listdir(S):
    if f not in ('arms.jsonl', 'labels.jsonl'): os.symlink(f'{S}/{f}', f'{T}/{f}')
arms.gate1(P, T) if k == 'gate1' else arms.gate2(P, T, f'{S}/sfm'); f = 'arms.jsonl' if k == 'gate1' else 'labels.jsonl'; a, b = open(f'{S}/{f}').read().splitlines(), open(f'{T}/{f}').read().splitlines(); d = sum(x != y for x, y in zip(a, b)); w = 0.
for x, y in zip(a, b):
    if x != y: x, y = json.loads(x), json.loads(y); w = max([w]+[abs(x[q]-y[q]) if isinstance(x[q], (int, float)) and isinstance(y.get(q), (int, float)) else (0 if x[q] == y.get(q) else 9) for q in x])
print(k, n, 'lines', len(a), len(b), 'different', d, 'largest difference', w, 'depth_guard from', sys.modules['depth_guard'].__file__.split('/')[-2], round(time.time()-t0), 's')
