"""C06_lines_claim2 candidate 2: S1 paragraph 2, effect of the common-origin label (-1.1, -2.3, -4.2 points per sd).
Paper: "-1.1 [-3.6, .8] if UniDepthV2, UniK3D and FoundationGeo are three families of their own, -2.3 [-4.5, -.3] if
FoundationGeo is counted with MoGe, and -4.2 [-5.6, -2.3] with the line table we had fixed first".
The first two come from experiments/R2/a_dimed.py (FAM keeps depth_pro and the four depthpro2 sizes as two families), the
third from experiments/X6_claim1/lines/C/nums2.py (LINES_SPEC: FG in MoGe, UniDepthV2+UniK3D, Depth Pro 1+2).
(a) runs nums2.main unchanged (its data file rebuilt in a scratch folder with extract.py's reader) and shows the three
printed R2-regression lines equal the stored nums2.txt; shows the stored R2 json values.
(b) the same regression for the label sets that the paper's wording describes if Depth Pro 1 and 2 are one line, as the
paper's definition of a line (same maker) and the legend of Table 3 say, and for the Uni merge alone.
Read-only outside the audit folder and the session scratch folder.
usage: python C06_lines_claim2_2.py <folder of the published per-photo results> <scratch folder>"""
import contextlib
import hashlib
import io
import itertools as it
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

RA = Path(__file__).resolve().parents[3]
C = RA/'experiments'/'X6_claim1'/'lines'/'C'
sys.path.insert(0, str(C))
import nums2  # noqa: E402

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
FN, MS = re.compile(rb'"filename":\s*"([^"]+)"'), re.compile(rb'"metric_scale":\s*([-+0-9.eE]+)')


def build(root, out):
    """Same reader as lines/C/extract.py (dimed part only; nums2 does not read gate1.npz)."""
    def locked(scene): return int(hashlib.sha256(b'v6split1:eth3d:'+scene.encode()).hexdigest(), 16) % 100 >= 80

    def place(ds, f):
        p = f.split('/')
        if ds in ('KITTI', 'ETH3D'): return p[0]
        if ds == 'DIODE': return '/'.join(p[1:4])
        if ds == 'HAMMER': return re.match(r'scene\d+', p[0]).group(0)
        return f
    runs = sorted(p.name for p in root.iterdir() if p.is_dir()); d = {}
    for r in runs:
        for ds in SETS:
            q = root/r/f'{ds}.jsonl'
            if not q.exists(): continue
            for line in open(q, 'rb'):
                f = FN.search(line).group(1).decode()
                if ds == 'ETH3D' and locked(f.split('/')[0]): continue
                m = MS.search(line); s = float(m.group(1)) if m else 0.
                if s > 0: d.setdefault((ds, place(ds, f), f), {})[r] = -np.log(s)
    keys = sorted(d); E = np.full((len(keys), len(runs)), np.nan, np.float32); ix = {r: i for i, r in enumerate(runs)}
    for i, k in enumerate(keys):
        for r, v in d[k].items(): E[i, ix[r]] = v
    np.savez(out/'dimed.npz', E=E, runs=runs, ds=[k[0] for k in keys], pl=[k[1] for k in keys], fn=[k[2] for k in keys])


def regression(z, mappings, seed=1):
    """Copy of the R2-regression block of nums2.main, with the label mappings as an argument (fresh rng)."""
    R = list(z['runs']); ds = z['ds']; X = lambda ms: z['E'][:, [R.index(m) for m in ms]].astype(float); rng = np.random.default_rng(seed)
    FAM = {**{m: 'moge' for m in ('moge2', 'moge2_vitb', 'moge2_vits', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'metricanything_pointmap')}, 'foundationgeo': 'fg', **{m: 'ud' for m in ('unidepth_v2', 'unidepth_v2_vitb', 'unidepth_v2_vits')}, **{m: 'uk' for m in ('unik3d', 'unik3d_vitb', 'unik3d_vits')}, 'depth_pro': 'dp', **{m: 'dp2' for m in ('depthpro2', 'depthpro2_b', 'depthpro2_h', 'depthpro2_s')}}
    ms = list(FAM); E = X(ms); M = np.array([[np.abs(E[ds == s, i]).mean() for s in SETS] for i in range(len(ms))]); rho = np.mean([np.corrcoef(E[ds == s].T) for s in SETS], 0); pa = list(it.combinations(range(len(ms)), 2))
    g = np.array([100*np.mean([1-np.abs(E[ds == s][:, [i, j]].mean(1)).mean()/min(M[i, k], M[j, k]) for k, s in enumerate(SETS)]) for i, j in pa]); r = np.array([rho[p] for p in pa])
    acc = np.array([[np.mean(np.maximum(M[i], M[j])/np.minimum(M[i], M[j])), M[i].mean()+M[j].mean(), abs(M[i].mean()-M[j].mean())] for i, j in pa])
    out = []
    for tag, mp in mappings:
        f = [mp.get(FAM[m], FAM[m]) for m in ms]; y = np.array([f[i] == f[j] for i, j in pa], float); sd = lambda A: (A-A.mean(0))/A.std(0)
        fit = lambda *c: np.linalg.lstsq(np.c_[np.ones(len(pa)), sd(np.column_stack(c))], g, rcond=None)[0][1:]
        ix = {p: k for k, p in enumerate(pa)}; bs = []
        for _ in range(1500):
            c = rng.integers(0, len(ms), len(ms)); k = [ix[tuple(sorted(p))] for p in it.combinations(c, 2) if p[0] != p[1]]
            if 0 < y[k].mean() < 1: Z = lambda *q: np.linalg.lstsq(np.c_[np.ones(len(k)), sd(np.column_stack(q)[k])], g[k], rcond=None)[0][1:]; bs.append([Z(acc, y)[-1], *Z(acc, y, r)[-2:]])
        q = np.percentile(bs, [2.5, 97.5], axis=0); pt = [fit(acc, y)[-1], *fit(acc, y, r)[-2:]]
        out.append(f'{tag} | same-line pairs {int(y.sum())} | label alone {pt[0]:.1f} [{q[0, 0]:.1f}, {q[1, 0]:.1f}]; label with rho {pt[1]:.1f} [{q[0, 1]:.1f}, {q[1, 1]:.1f}] (exact point {pt[1]:+.4f})')
    return out


def main(argc: int, *argv: str) -> int:
    pub = Path(argv[1] if argc > 1 else '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main')
    scr = Path(argv[2] if argc > 2 else '/private/tmp/claude-501/s/696709316433/scratchpad/c06_lines_claim2'); scr.mkdir(parents=True, exist_ok=True)
    if not (scr/'dimed.npz').exists(): build(pub, scr)
    # (a) original nums2.main, unchanged code, data from the scratch folder
    nums2.H = scr; buf = io.StringIO()
    with contextlib.redirect_stdout(buf): nums2.main(1, 'nums2.py')
    new = [l for l in buf.getvalue().splitlines() if l.startswith('R2 regression')]
    old = [l for l in open(C/'nums2.txt').read().splitlines() if l.startswith('R2 regression')]
    print('(a) nums2.py, original code, rerun:'); [print('   ', l) for l in new]
    print('    identical to stored nums2.txt lines:', new == old)
    J = json.load(open(RA/'experiments'/'R2'/'a_dimed.json'))
    for k in ('lineage_fg_separate', 'lineage_fg_in_moge'):
        v = J[k]['coef_pct_per_sd']['same lineage, with rho']; print(f'    R2 a_dimed.json {k}: same pairs {J[k]["same_pairs"]}, label with rho {v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]')
    print('    R2 FAM: depth_pro and depthpro2 (4 sizes) are SEPARATE families in both R2 configurations; LINES_SPEC merges them.')
    # (b) what the paper's wording describes, with Depth Pro 1+2 as one line (paper section 3.2: a line = same weights or same maker; Table 3 legend)
    z = np.load(scr/'dimed.npz')
    maps = [('A  as R2 fg_separate (UD, UK, FG, DP, DP2 own families)', {}),
            ('A* as worded, DP1+2 one line (UD, UK, FG own families)', {'dp2': 'dp'}),
            ('B  as R2 fg_in_moge (UD, UK, DP, DP2 own families)', {'fg': 'moge'}),
            ('B* as worded, FG in MoGe, DP1+2 one line', {'fg': 'moge', 'dp2': 'dp'}),
            ('C- FG in MoGe, Uni merged, DP1 and DP2 apart', {'fg': 'moge', 'ud': 'uni', 'uk': 'uni'}),
            ('C  LINES_SPEC (FG in MoGe, Uni merged, DP1+2)', {'fg': 'moge', 'ud': 'uni', 'uk': 'uni', 'dp2': 'dp'})]
    print('(b) same regression, fresh rng(1) per call (intervals are draws; point values exact):')
    for l in regression(z, maps): print('   ', l)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
