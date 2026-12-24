"""Own reader. Per-photo e = -ln(metric_scale) for every public DIMED run needed, plus Gate 1 records (spent, exposed). Locked ETH3D scenes are dropped before anything but the file name is read."""
import gzip, hashlib, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path('/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main')
REC = Path('/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records')
OUT = Path(__file__).parent
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
RUNS = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
FN, MS = re.compile(rb'"filename":\s*"([^"]+)"'), re.compile(rb'"metric_scale":\s*([-+0-9.eE]+)')

def locked(scene):
    return int(hashlib.sha256(b'v6split1:eth3d:' + scene.encode()).hexdigest(), 16) % 100 >= 80

def place(ds, f):
    p = f.split('/')
    if ds in ('KITTI', 'ETH3D'): return p[0]
    if ds == 'DIODE': return '/'.join(p[1:4])
    if ds == 'HAMMER': return re.match(r'scene\d+', p[0]).group(0)
    return f

def main(argc, *argv):
    d = {}; miss = {}
    for r in RUNS:
        for ds in SETS:
            q = ROOT/r/f'{ds}.jsonl'
            if not q.exists(): miss[f'{r}/{ds}'] = 'no file'; continue
            for l in open(q, 'rb'):
                f = FN.search(l).group(1).decode()
                if ds == 'ETH3D' and locked(f.split('/')[0]): continue
                m = MS.search(l); s = float(m.group(1)) if m else 0.
                if s > 0: d.setdefault((ds, place(ds, f), f), {})[r] = -np.log(s)
                else: miss[f'{r}/{ds}'] = miss.get(f'{r}/{ds}', 0) + 1
    keys = sorted(d); E = np.full((len(keys), len(RUNS)), np.nan, np.float32); ix = {r: i for i, r in enumerate(RUNS)}
    for i, k in enumerate(keys):
        for r, v in d[k].items(): E[i, ix[r]] = v
    np.savez(OUT/'dimed.npz', E=E, runs=RUNS, ds=[k[0] for k in keys], pl=[k[1] for k in keys], fn=[k[2] for k in keys])
    g = {}
    for f in ('zedd', 'rellis', 'fiord'):
        for l in gzip.open(REC/f'{f}.jsonl.gz', 'rt'):
            r = json.loads(l); g.setdefault((r['family'], r['scene'], r['id']), {})[r['arm']] = r['e_med']
    arms = sorted({a for v in g.values() for a in v}); gk = sorted(g); G = np.array([[g[k].get(a, np.nan) for a in arms] for k in gk])
    np.savez(OUT/'gate1.npz', E=G, runs=arms, ds=[k[0] for k in gk], pl=[k[1] for k in gk], fn=[k[2] for k in gk])
    print('missing', miss); print(len(keys), 'dimed photos', E.shape); print('gate', len(gk), arms)
    for r in RUNS: print('%-34s' % r, [int(np.isfinite(E[np.array([k[0] == s for k in keys]), ix[r]]).sum()) for s in SETS])
    return 0

if __name__ == '__main__':
    a = sys.argv; exit(main(len(a), *a))
