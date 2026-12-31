import json, collections, os, sys
from pathlib import Path
root = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native')
recs = [json.loads(l) for l in (root/'frames.jsonl').read_text().splitlines() if l.strip()]
print('records', len(recs))
print('keys', sorted(set(k for r in recs for k in r)))
c = collections.Counter((r.get('role'), r.get('split'), r.get('status')) for r in recs)
print('role/split/status', dict(c))
fam = collections.Counter((r.get('dataset') or r.get('family'), r.get('role')) for r in recs)
print('family x role', dict(fam))
grp = collections.defaultdict(set)
for r in recs:
    grp[(r.get('dataset') or r.get('family'), r.get('role'))].add(r.get('group') or r.get('scene'))
print('groups family x role', {k: len(v) for k, v in grp.items()})
perg = collections.Counter((r.get('dataset'), r.get('role'), r.get('group')) for r in recs)
print('frames per group distribution', collections.Counter((k[0], k[1], v) for k, v in perg.items()))
# bucket ranges per role
br = collections.defaultdict(list)
for r in recs: br[r.get('role')].append(r.get('bucket'))
print('bucket range per role', {k: (min(v), max(v)) for k, v in br.items()})
# npz bytes per family x role
by = collections.Counter(); miss = 0
listed = set()
for r in recs:
    p = root / r['npz']
    listed.add(p.resolve())
    if p.is_file(): by[(r.get('dataset'), r.get('role'))] += p.stat().st_size
    else: miss += 1
print('npz bytes family x role', dict(by), 'missing', miss)
# all files on disk under native
allf = [p for p in root.rglob('*') if p.is_file()]
tot = sum(p.stat().st_size for p in allf)
npzs = [p for p in allf if p.suffix == '.npz']
unl = [p for p in npzs if p.resolve() not in listed]
print('files on disk', len(allf), 'bytes', tot, 'npz', len(npzs), 'npz not in manifest', len(unl))
ext = collections.Counter(p.suffix for p in allf); print('ext', dict(ext))
for d in sorted(root.iterdir()):
    if d.is_dir():
        fs = [p for p in d.rglob('*') if p.is_file()]
        print(d.name, len(fs), sum(p.stat().st_size for p in fs), 'subdirs', len([x for x in d.iterdir() if x.is_dir()]))
print('example rec', {k: v for k, v in recs[0].items() if k not in ('K',)})
