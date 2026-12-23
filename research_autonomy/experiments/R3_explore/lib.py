"""Shared data access and scoring for round 3 idea tests. All data here is exposed: a pass is a ticket to a registered test, not a result.

Scenes are split once, by hash, into a `dev` half (tune freely) and a `judge` half (score once per idea with a frozen method).
judge() writes every call to judge_log.jsonl, so the number of looks is known when results are read.

  import sys; sys.path.insert(0, '<this directory>'); import lib
  rows = lib.pack('arkv', half='dev')              image rows with rgb, K, truth samples and model depth maps (lazy: row.load())
  recs = lib.records('arkv')                        saved per-image records {model: {(id, reg): record}}
  pub  = lib.published('moge2')                     public per-image results on seven benchmarks {(set, scene, image): e}
  lib.judge('my-idea', base, new)                   base/new: {(family, scene, image): e} for the same images, judge half only
"""
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRATCH = Path('/private/tmp/claude-501/s/926784174036/scratchpad')
PACK, DIMED = SCRATCH/'pack/devpack', SCRATCH/'dimed'
ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
VIDEO = ['eth3d', 'arkv', 'av2']
sys.path.insert(0, str(HERE.parent/'R1'))


def _h(s):
    return hashlib.sha256(f'r3explore:{s}'.encode()).hexdigest()


def halves(scenes):
    """Alternate over the hash order, so each half gets an equal number of scenes."""
    return {s: ('dev', 'judge')[i % 2] for i, s in enumerate(sorted(set(scenes), key=_h))}


class Row(dict):
    def load(self):
        z = np.load(self['path']); return {k: z[k] for k in z.files}


def pack(d, half='dev'):
    """d in eth3d, arkv, av2. half in dev, judge, all. Families inside ETH3D (indoor, outdoor) are split separately."""
    R = [json.loads(x) for x in open(PACK/d/'index.jsonl')]; by = collections.defaultdict(set)
    for r in R:
        by[r['family']].add(r['scene'])
    H = {(f, s): v for f, S in by.items() for s, v in halves(S).items()}
    return [Row(r, path=str(PACK/d/r['file']), half=H[r['family'], r['scene']]) for r in R if half in ('all', H[r['family'], r['scene']])]


def records(d):
    """d in eth3d, arkv, av2, tumref_eval, bench/<set>. reg: U no intrinsics, K true, S focal from SfM. Fields include e_med, fov, fov_gt."""
    out = {}
    for p in sorted((PACK/'records'/d).glob('*.jsonl')):
        if p.stem != 'labels':
            out[p.stem] = {(r['id'], r['reg']): r for r in map(json.loads, open(p))}
    return out


def sample(logmap, uvz):
    """Nearest-pixel lookup of a log-depth map at the truth samples."""
    h, w = logmap.shape; return logmap[np.clip((uvz[:, 1]*h).astype(int), 0, h-1), np.clip((uvz[:, 0]*w).astype(int), 0, w-1)]


def err(logmap, uvz):
    """e = median ln(pred/truth); positive = too far."""
    return float(np.nanmedian(sample(logmap, uvz)-np.log(uvz[:, 2])))


def ensemble(z, reg='U'):
    """Frozen ensemble: mean of the four members' log depths."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.mean([np.log(z[f'{m}_{reg}'].astype(np.float32)) for m in ENS], 0)


def published(run):
    """Public per-image results (DIMED), e = -ln(metric_scale), locked ETH3D scenes dropped. Run names are the folders of dimed/results/main; `_withK` = true focal given."""
    import r10_dimed
    out = {}
    for ds in r10_dimed.SETS:
        for r in map(json.loads, open(DIMED/'results/main'/run/f'{ds}.jsonl')):
            g = r10_dimed.group(ds, r['filename']); s = r.get('metric_scale')
            if s and s > 0 and not (ds == 'ETH3D' and r10_dimed.locked(g)):
                out[ds, g, r['filename']] = -float(np.log(s))
    return out


def split(E, half):
    """Keep one half of the scenes of {(family, scene, image): value}."""
    H = half_map(); return {k: v for k, v in E.items() if H[k[:2]] == half}


def compare(base, new, draws=2000, seed=0):
    """Mean |e| per scene, then per family, then over families, with a scene bootstrap. gain_pct > 0 means new is better. NaN in new counts as a failure and keeps base."""
    assert set(base) == set(new), 'base and new must cover the same images; do not drop failures'
    by = collections.defaultdict(lambda: collections.defaultdict(list)); fails = 0
    for k, b in base.items():
        n = new[k]; bad = not np.isfinite(n); fails += bad; by[k[0]][k[1]].append((abs(b), abs(b) if bad else abs(n)))
    rng = np.random.default_rng(seed); A = {f: np.array([np.mean(v, 0) for v in S.values()]) for f, S in by.items()}
    boot = {f: a[rng.integers(0, len(a), (draws, len(a)))].mean(1) for f, a in A.items()}; g = lambda m: 100*(1-m[..., 1]/m[..., 0])
    line = lambda a, b, n: dict(base=float(a[0]), new=float(a[1]), gain_pct=float(g(a)), ci=[float(x) for x in np.percentile(g(b), [2.5, 97.5])], scenes=n)
    return dict(macro=line(np.mean([a.mean(0) for a in A.values()], 0), np.mean(list(boot.values()), 0), sum(map(len, A.values()))), families={f: line(a.mean(0), boot[f], len(a)) for f, a in A.items()}, images=len(base), failures=int(fails))


def judge(idea, base, new, note=''):
    """Score a frozen method on the judge half and log the look. Pass only judge-half images."""
    H = half_map(); assert all(H.get(k[:2]) == 'judge' for k in base), 'judge() takes judge-half images only'
    r = compare(base, new)
    with open(HERE/'judge_log.jsonl', 'a') as f:
        f.write(json.dumps(dict(time=time.strftime('%F %T'), idea=idea, note=note, **r))+'\n')
    return r


_KNOWN = {}


def half_map():
    """{(family, scene): half} from the full scene lists, so a subset cannot shift the split. ETH3D scenes get the same half in both sources."""
    if not _KNOWN:
        eth = {}
        for d in VIDEO:
            for r in pack(d, 'all'):
                _KNOWN[r['family'], r['scene']] = r['half']
                if d == 'eth3d':
                    eth[r['scene']] = r['half']
        by = collections.defaultdict(set)
        for f, s, _ in published('moge2'):
            by[f].add(s)
        _KNOWN.update({(f, s): v for f, S in by.items() for s, v in (halves(S) if f != 'ETH3D' else {x: eth[x] for x in S}).items()})
    return _KNOWN
